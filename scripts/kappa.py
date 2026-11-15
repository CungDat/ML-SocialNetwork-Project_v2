"""Cohen's kappa giữa hai người gán nhãn độc lập (Slice 1.4).

Chạy: python scripts/kappa.py [--file data/gold/to_label.csv] [--no-report]
Đọc cột label_a và label_b (CLEAN/OFFENSIVE/HATE). Mã thoát 0 nếu kappa >= kappa_min, 2 nếu thấp hơn (dừng,
sửa docs/community_standards.md rồi gán lại phần bất đồng). Kết quả (không chứa văn bản) ghi qua write_report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.annotation import agreement_report  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("gold")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default=str(ROOT / cfg["paths"]["to_label"]))
    p.add_argument("--no-report", action="store_true", help="không ghi results/ (dùng khi thử)")
    args = p.parse_args(argv)
    df = pd.read_csv(args.file, encoding="utf-8", dtype=str, keep_default_na=False)
    rep = agreement_report(df, cfg)
    print(json.dumps({k: v for k, v in rep.items() if k != "disagreement_ids"}, ensure_ascii=False, indent=2))
    print(f"Số câu bất đồng: {rep['n_disagreements']} (id đầu: {rep['disagreement_ids'][:10]})")
    if not args.no_report:
        out = write_report(cfg["reports"]["agreement"], {k: v for k, v in rep.items() if k != "disagreement_ids"},
                           meta={"dataset": "gold", "split": "double_annotation", "synthetic": False})
        print(f"Written: {out}")
    if not rep["meets_kappa_min"]:
        print(f"DỪNG: kappa < {cfg['kappa_min']}. Sửa tiêu chuẩn gán nhãn rồi gán lại phần bất đồng.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
