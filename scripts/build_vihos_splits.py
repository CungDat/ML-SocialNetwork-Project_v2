"""Dựng split ViHOS (clean + make_splits) và ghi thống kê qua write_report.

Chạy: python scripts/build_vihos_splits.py
Kết quả: results/vihos_splits.json (synthetic=False). Số trong docs/data_cards/vihos.md lấy từ file này.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402


def main() -> None:
    setup_utf8()
    splits, stats = build_vihos_splits()
    per_split = {}
    for name, df in splits.items():
        n = int(len(df))
        pos = int(df["label"].sum())
        per_split[name] = {
            "n": n,
            "n_positive": pos,
            "positive_rate": (pos / n) if n else None,
        }
    metrics = {"clean_stats": stats, "per_split": per_split}
    out = write_report(
        "vihos_splits",
        metrics,
        meta={"dataset": "vihos", "split": "train/val/test (make_splits)", "synthetic": False},
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
