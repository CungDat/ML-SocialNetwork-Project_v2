"""Đo độ trễ POST /moderate qua HTTP, tuần tự, bằng văn bản ViHOS test thật. Ghi results/latency_service_<label>.json.

Máy cục bộ (tự mở server với DB tạm):   python scripts/bench_latency.py
Service đang chạy sẵn (vd docker):       python scripts/bench_latency.py --url http://127.0.0.1:8000 --label docker
Lưu ý với --url: các văn bản đo được LƯU vào DB của service đó; dùng DB bỏ đi.
Điều kiện đo (máy cắm điện, tải nền, ...) và nhận định do người viết, script không đoán.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402

LIBRARIES = ("fastapi", "uvicorn", "httpx", "scikit-learn", "numpy")


class BenchFailed(RuntimeError):
    pass


def run_bench(client, texts: list[str], warmup: int, n: int | None, clock=time.perf_counter) -> dict:
    """Gửi từng văn bản một (mỗi lần một content_id mới); warm-up không tính vào số đo."""
    if not texts or warmup < 0 or (n is not None and n < 1):
        raise ValueError("cần ít nhất một văn bản, warmup >= 0 và n >= 1")
    measured = texts[:n]
    plan = [texts[i % len(texts)] for i in range(warmup)] + measured
    run = uuid.uuid4().hex[:10]
    times, actions = [], Counter()
    for i, text in enumerate(plan):
        start = clock()
        response = client.post("/moderate", json={"content_id": f"bench-{run}-{i}", "text": text})
        elapsed = (clock() - start) * 1000
        if response.status_code != 200:
            raise BenchFailed(f"/moderate trả {response.status_code}")
        body = response.json()
        if body["degraded"]:
            raise BenchFailed(f"quyết định degraded ({body['trace'].get('fallback_reason')}): số đo không có nghĩa")
        if i >= warmup:
            times.append(elapsed)
            actions[body["action"]] += 1
    t = np.array(times)
    chars = np.array([len(x) for x in measured])
    return {
        "n": len(times), "warmup": warmup, "degraded": 0,
        "latency_ms": {"min": float(t.min()), "mean": float(t.mean()), "p50": float(np.percentile(t, 50)),
                       "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)), "max": float(t.max())},
        "text_chars": {"p50": float(np.percentile(chars, 50)), "p95": float(np.percentile(chars, 95)),
                       "max": int(chars.max())},
        "actions": dict(actions),
    }


def report(metrics: dict, label: str, cfg: dict) -> Path:
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise ValueError("label chỉ gồm a-z, 0-9, _")
    return write_report(f"latency_service_{label}", metrics, meta={
        "dataset": "vihos", "split": "test", "synthetic": False, "target": label, "concurrency": 1,
        "text_source": "ViHOS test sau làm sạch",
        "client_note": "client HTTP tuần tự trên cùng máy, qua loopback; môi trường dưới đây là của client",
        "server_note": "tiến trình python trên máy client" if label == "local" else "xem services/moderation/Dockerfile",
        "cpu": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "platform": platform.platform(), "libraries": {name: metadata.version(name) for name in LIBRARIES},
        "model_version": cfg["scorer"]["model_version"],
    })


def _serve(db_path: str, port: int) -> None:
    import uvicorn

    from services.moderation.app import create_app
    from services.moderation.factory import build_service

    uvicorn.run(create_app(build_service(db_path=Path(db_path)), None, run_worker=True),
                host="127.0.0.1", port=port)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(client, server, seconds: float) -> None:
    import httpx

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server is not None and server.poll() is not None:
            raise BenchFailed("server thoát sớm")
        try:
            health = client.get("/health").json()
            if health["model"] != "ok":
                raise BenchFailed("service đang degraded; chạy: python tasks.py results")
            return
        except httpx.HTTPError:
            time.sleep(0.3)
    raise BenchFailed("server không lên")


def main() -> int:
    setup_utf8()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="đo service đang chạy sẵn (phải kèm --label)")
    parser.add_argument("--label", help="tên đích đo, dùng trong tên file kết quả")
    parser.add_argument("--serve", nargs=2, metavar=("DB", "PORT"), help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.serve:
        _serve(a.serve[0], int(a.serve[1]))
        return 0
    if bool(a.url) != bool(a.label):
        parser.error("--url và --label phải đi cùng nhau")
    import httpx

    cfg = load_config("service")
    bench = cfg["bench"]
    texts = build_vihos_splits()[0]["test"]["text"].tolist()
    server = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        url = a.url
        if not url:
            port = _free_port()
            url = f"http://127.0.0.1:{port}"
            server = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--serve", str(Path(tmp) / "bench.sqlite3"),
                 str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            with httpx.Client(base_url=url, timeout=bench["timeout_s"]) as client:
                _wait_ready(client, server, bench["timeout_s"])
                metrics = run_bench(client, texts, bench["warmup"], bench["n"])
        except (BenchFailed, httpx.HTTPError) as e:
            print(f"ĐO LỖI: {e}", file=sys.stderr)
            return 1
        finally:
            if server is not None:
                server.terminate()
                server.wait(timeout=20)
    out = report(metrics, a.label or "local", cfg)
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
