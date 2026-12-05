"""Tự đánh giá: ảnh hưởng của gần-trùng train/test (REVIEW F-25) và đo độ trễ lặp lại kèm điều kiện máy."""
import numpy as np
import pandas as pd
import pytest

import scripts.bench_latency as bench
import scripts.near_duplicates as near
from src.common.config import load_config

CFG = load_config("quality")["near_duplicate"]


def frame(texts, keys=None):
    return pd.DataFrame({"text": texts, "label": [0] * len(texts),
                         "_loose_key": keys or [t.replace(" ", "") for t in texts]})


def test_near_duplicates_are_found_by_loose_key_or_cosine():
    train = frame(["hôm nay trời đẹp quá đi", "một câu hoàn toàn khác"], ["homnay", "khac"])
    test = frame(["hôm nay trời đẹp quá điii", "chuyện không liên quan gì", "xyz"], ["x1", "x2", "khac"])
    flags, sim = near.near_duplicate_mask(train, test, CFG)
    assert flags.tolist() == [True, False, True]
    assert sim[0] > CFG["cosine"] > sim[1]


def test_report_compares_metrics_with_and_without_them():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.9, 0.9])
    m = near.compare(y, p, np.array([True, True, False, False]))
    assert m["all"]["n"] == 4 and m["without_near_duplicates"]["n"] == 2 and m["only_near_duplicates"]["n"] == 2
    assert m["only_near_duplicates"]["accuracy"] == 1.0 and m["without_near_duplicates"]["accuracy"] == 0.5
    assert "accuracy" not in m, "không để bảng so sánh nhặt làm kết quả hệ thống"


def test_idle_worker_does_not_take_the_write_lock(tmp_path):
    """Hỏi việc mỗi poll_s mà giữ khóa ghi thì request của người dùng phải chờ (đuôi độ trễ)."""
    import sqlite3

    from services.moderation.store import Store

    store = Store(tmp_path / "w.sqlite3", clock=lambda: 100.0, busy_timeout_s=0.05)
    holder = sqlite3.connect(tmp_path / "w.sqlite3", isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        assert store.claim_job(30, 5) is None
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_machine_conditions_are_recorded_without_personal_data():
    c = bench.machine_conditions()
    assert {"cpu", "cpu_count", "total_ram_gb", "on_ac_power", "platform", "python"} <= set(c)
    import getpass

    assert getpass.getuser().lower() not in str(c).lower()


def test_repeat_summary_aggregates_runs():
    runs = [{"latency_ms": {"p50": 10.0, "p95": 20.0, "p99": 30.0}, "n": 5},
            {"latency_ms": {"p50": 14.0, "p95": 22.0, "p99": 90.0}, "n": 5}]
    s = bench.summarise_repeats(runs)
    assert s["n_runs"] == 2 and s["p50"] == {"median": 12.0, "min": 10.0, "max": 14.0}
    assert s["p99"]["max"] == 90.0
    with pytest.raises(ValueError):
        bench.summarise_repeats(runs[:1])
