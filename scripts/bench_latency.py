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


def _backend_headers() -> dict:
    """Nếu service bật token backend (BACKEND_TOKEN) thì gửi kèm."""
    token = os.environ.get("BACKEND_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def run_bench(client, texts: list[str], warmup: int, n: int | None, clock=time.perf_counter) -> dict:
    """Gửi từng văn bản một (mỗi lần một content_id mới); warm-up không tính vào số đo."""
    if not texts or warmup < 0 or (n is not None and n < 1):
        raise ValueError("cần ít nhất một văn bản, warmup >= 0 và n >= 1")
    measured = texts[:n]
    plan = [texts[i % len(texts)] for i in range(warmup)] + measured
    run = uuid.uuid4().hex[:10]
    times, actions, versions = [], Counter(), set()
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
            versions.add(str(body["trace"].get("model_version")))
    t = np.array(times)
    chars = np.array([len(x) for x in measured])
    return {
        "n": len(times), "warmup": warmup, "degraded": 0, "model_version": "+".join(sorted(versions)),
        "latency_ms": {"min": float(t.min()), "mean": float(t.mean()), "p50": float(np.percentile(t, 50)),
                       "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)), "max": float(t.max())},
        "text_chars": {"p50": float(np.percentile(chars, 50)), "p95": float(np.percentile(chars, 95)),
                       "max": int(chars.max())},
        "actions": dict(actions),
    }


def machine_conditions() -> dict:
    """Điều kiện đo script tự đọc được. Tải nền và cách đặt máy vẫn do người ghi. Không có tên người dùng."""
    ram, ac = None, None
    if sys.platform == "win32":
        import ctypes

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ext")]

        class Power(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("percent", ctypes.c_byte),
                        ("saver", ctypes.c_byte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

        m = Memory(length=ctypes.sizeof(Memory))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram = round(m.total / 2**30, 1)
        power = Power()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) and power.ac in (0, 1):
            ac = bool(power.ac)
    else:
        try:
            ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError):
            pass
    return {"cpu": platform.processor(), "cpu_count": os.cpu_count(), "total_ram_gb": ram, "on_ac_power": ac,
            "platform": platform.platform(), "python": platform.python_version()}


def summarise_repeats(runs: list[dict]) -> dict:
    if len(runs) < 2:
        raise ValueError("cần ít nhất 2 lần đo")
    out = {"n_runs": len(runs), "n_per_run": runs[0]["n"]}
    for key in ("p50", "p95", "p99"):
        values = [r["latency_ms"][key] for r in runs]
        out[key] = {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}
    return out


def default_label(cfg: dict) -> str:
    """PhoBERT ghi file riêng để không đè số đo TF-IDF."""
    return "local_phobert" if cfg["scorer"]["kind"] == "phobert" else "local"


def report(metrics: dict, label: str, cfg: dict) -> Path:
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise ValueError("label chỉ gồm a-z, 0-9, _")
    return write_report(f"latency_service_{label}", metrics, meta={
        "dataset": "vihos", "split": "test", "synthetic": False, "target": label, "concurrency": 1,
        "text_source": "ViHOS test sau làm sạch",
        "client_note": "client HTTP tuần tự trên cùng máy, qua loopback; môi trường dưới đây là của client",
        "server_note": "tiến trình python trên máy client" if label.startswith("local") else "xem services/moderation/Dockerfile",
        "cpu": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "platform": platform.platform(), "libraries": {name: metadata.version(name) for name in LIBRARIES},
        "model_version": metrics.get("model_version"), "conditions": machine_conditions(),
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
    parser.add_argument("--repeat", type=int, default=1, help="đo nhiều lần, ghi thêm latency_service_<label>_repeats")
    parser.add_argument("--serve", nargs=2, metavar=("DB", "PORT"), help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.serve:
        _serve(a.serve[0], int(a.serve[1]))
        return 0
    if bool(a.url) != bool(a.label):
        parser.error("--url và --label phải đi cùng nhau")
    import httpx

    from services.moderation.factory import service_config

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
            with httpx.Client(base_url=url, timeout=bench["timeout_s"], headers=_backend_headers()) as client:
                _wait_ready(client, server, bench["timeout_s"])
                runs = [run_bench(client, texts, bench["warmup"], bench["n"]) for _ in range(max(a.repeat, 1))]
                metrics = runs[-1]
        except (BenchFailed, httpx.HTTPError) as e:
            print(f"ĐO LỖI: {e}", file=sys.stderr)
            return 1
        finally:
            if server is not None:
                server.terminate()
                server.wait(timeout=20)
    label = a.label or default_label(service_config())
    if len(runs) > 1:
        out = write_report(f"latency_service_{label}_repeats", {**summarise_repeats(runs), "runs": runs}, meta={
            "dataset": "vihos", "split": "test", "synthetic": False, "target": label, "concurrency": 1,
            "conditions": machine_conditions(),
            "client_note": "client HTTP tuần tự trên cùng máy; tải nền không được kiểm soát"})
    else:
        out = report(metrics, label, cfg)
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
