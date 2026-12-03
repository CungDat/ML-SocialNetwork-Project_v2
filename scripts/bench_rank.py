"""Đo độ trễ POST /rank qua HTTP, tuần tự, trên dữ liệu MÔ PHỎNG -> results/simulated/latency_rank_<label>.json.

Máy cục bộ (tự mở server):  python scripts/bench_rank.py
Service đang chạy sẵn:      python scripts/bench_rank.py --url http://127.0.0.1:8100 --label docker
Mỗi người dùng được hỏi một lần nên không đo trúng cache. Điều kiện đo và nhận định do người viết.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402


class BenchFailed(RuntimeError):
    pass


def run_bench(client, users: list[int], warmup: int, limit: int, clock=time.perf_counter) -> dict:
    """warmup người dùng đầu không tính; mỗi người dùng một request."""
    if len(users) < 1 or warmup < 0:
        raise ValueError("cần ít nhất một người dùng và warmup >= 0")
    times, items = [], []
    # warm-up dùng limit khác nên không làm đầy cache cho phần đo
    plan = [(users[i % len(users)], limit + 1, False) for i in range(warmup)] + [(u, limit, True) for u in users]
    for user, size, measured in plan:
        start = clock()
        response = client.post("/rank", json={"user_id": user, "limit": size})
        elapsed = (clock() - start) * 1000
        if response.status_code != 200:
            raise BenchFailed(f"/rank trả {response.status_code}")
        body = response.json()
        if body["degraded"] or (measured and body["cached"]):
            raise BenchFailed("phản hồi degraded hoặc trúng cache: số đo không có nghĩa")
        if measured:
            times.append(elapsed)
            items.append(len(body["items"]))
    t = np.array(times)
    return {
        "n": len(times), "warmup": warmup, "limit": limit, "mean_items_returned": float(np.mean(items)),
        "latency_ms": {"min": float(t.min()), "mean": float(t.mean()), "p50": float(np.percentile(t, 50)),
                       "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)), "max": float(t.max())},
    }


def report(metrics: dict, label: str, seed: int):
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise ValueError("label chỉ gồm a-z, 0-9, _")
    return write_report(f"latency_rank_{label}", metrics, meta={
        "dataset": "newsfeed_sim", "split": "serving", "synthetic": True, "simulated_report": True,
        "sim_seed": seed, "target": label, "concurrency": 1,
        "client_note": "client HTTP tuần tự trên cùng máy, qua loopback; môi trường dưới đây là của client",
        "cpu": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "platform": platform.platform()})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    setup_utf8()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url")
    parser.add_argument("--label")
    a = parser.parse_args()
    if bool(a.url) != bool(a.label):
        parser.error("--url và --label phải đi cùng nhau")
    import httpx

    cfg = load_config("recommendation")
    bench = cfg["bench"]
    seed = int(load_config("base")["seed"])
    n_users = min(bench["n_users"], load_config("newsfeed")["sim"]["n_users"])
    server, url = None, a.url
    if not url:
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "services.recommendation.app:create_default_app", "--factory",
             "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(base_url=url, timeout=bench["timeout_s"]) as client:
            deadline = time.monotonic() + bench["timeout_s"]
            while True:
                try:
                    health = client.get("/health").json()
                    break
                except httpx.HTTPError:
                    if time.monotonic() > deadline or (server is not None and server.poll() is not None):
                        raise BenchFailed("service không lên")
                    time.sleep(0.5)
            if health["model"] != "ok":
                raise BenchFailed("service đang degraded; chạy scripts/eval_newsfeed.py")
            metrics = run_bench(client, list(range(n_users)), bench["warmup"], cfg["default_limit"])
        out = report(metrics, a.label or "local", seed)
    except (BenchFailed, httpx.HTTPError, ValueError) as e:
        print(f"ĐO LỖI: {e}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=20)
    print(f"Written (MÔ PHỎNG): {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
