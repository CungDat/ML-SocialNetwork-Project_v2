"""Đường precision/recall theo ngưỡng trên gold_dev, kèm precision ở các prevalence giả định.

Chạy: python scripts/threshold_report.py  -> results/threshold_curve_gold_dev.json
Script KHÔNG chọn ngưỡng. Bạn đọc bảng, ghi ngưỡng vào configs/thresholds.yaml và đổi status: chosen_on_gold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.ops import threshold_curve  # noqa: E402
from scripts.eval_gold import gold_path, load_active_scorer, load_gold  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["phobert"])
    a = p.parse_args(argv)
    cfg = load_config("quality")["curve"]
    try:
        texts, y = load_gold(gold_path("dev"))
        scorer = load_active_scorer(a.model) if a.model else load_active_scorer()
    except ValueError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    probs = np.array([scorer.score(t) for t in texts])
    curve = threshold_curve(y, probs, cfg["thresholds"], cfg["prevalences"])
    out = write_report(f"threshold_curve_{a.model}_gold_dev" if a.model else "threshold_curve_gold_dev", {"n": int(len(y)), "n_toxic": int(y.sum()), "curve": curve},
                       meta={"dataset": "gold", "split": "dev", "synthetic": False,
                             "model_version": scorer.model_version})
    print(f"{'ngưỡng':>7} {'precision':>10} {'recall':>8} {'FPR':>8}")
    for row in curve:
        cells = ["-" if row[k] is None else f"{row[k]:.3f}" for k in ("precision", "recall", "fpr")]
        print(f"{row['threshold']:>7.2f} {cells[0]:>10} {cells[1]:>8} {cells[2]:>8}")
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
