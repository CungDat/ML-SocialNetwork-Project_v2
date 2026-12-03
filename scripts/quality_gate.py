"""Cổng chất lượng trên test vàng, đọc file kết quả đã commit (nên chạy được trong CI không cần dữ liệu).

python scripts/quality_gate.py [--require]
Mã thoát: 0 đạt hoặc BỎ QUA (chưa có số gold hay chưa đặt mức), 1 trượt, 2 với --require mà không đánh giá được.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402


def load_cfg() -> dict:
    return load_config("quality")


def results_dir() -> Path:
    return ROOT / load_config("base")["paths"]["results"]


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--require", action="store_true", help="không được bỏ qua")
    a = p.parse_args(argv)
    gate = load_cfg()["gate"]
    limits = {k: gate[k] for k in ("min_macro_f1", "min_recall_toxic", "max_fpr") if gate[k] is not None}
    path = results_dir() / f"{gate['model']}_{gate['split']}.json"
    why = "chưa đặt mức nào trong configs/quality.yaml" if not limits else (
        f"chưa có {path.name}" if not path.exists() else None)
    if why:
        print(f"Cổng chất lượng BỎ QUA: {why}.")
        return 2 if a.require else 0
    m = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    values = {"min_macro_f1": m["macro_f1"], "min_recall_toxic": m["per_class"]["toxic"]["recall"],
              "max_fpr": 1 - m["per_class"]["clean"]["recall"]}
    failed = [f"{k}: {values[k]:.4f} so với mức {v}" for k, v in limits.items()
              if (values[k] > v if k.startswith("max") else values[k] < v)]
    if failed:
        print("Cổng chất lượng TRƯỢT: " + "; ".join(failed), file=sys.stderr)
        return 1
    print("Cổng chất lượng ĐẠT.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
