"""Chốt nhãn vàng và tách gold_dev / gold_test (Slice 1.4, REVIEW F-04).

Chạy: python scripts/split_gold.py [--file data/gold/to_label.csv]
Điều kiện: kappa >= kappa_min (trừ khi --ignore-kappa), mọi câu bất đồng đã có final_label, không trùng văn bản/id.
gold_dev dùng để CHỌN ngưỡng; gold_test chỉ dùng để đánh giá cuối. KHÔNG ghi đè file đã có trừ khi --force.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.annotation import agreement_report, split_gold  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("gold")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default=str(ROOT / cfg["paths"]["to_label"]))
    p.add_argument("--out-dev", default=str(ROOT / cfg["paths"]["dev"]))
    p.add_argument("--out-test", default=str(ROOT / cfg["paths"]["test"]))
    p.add_argument("--force", action="store_true")
    p.add_argument("--ignore-kappa", action="store_true", help="bỏ kiểm tra kappa (phải ghi rõ trong báo cáo)")
    p.add_argument("--no-report", action="store_true")
    args = p.parse_args(argv)

    outs = [Path(args.out_dev), Path(args.out_test)]
    if any(o.exists() for o in outs) and not args.force:
        print("Từ chối: file gold_dev/gold_test đã tồn tại. Dùng --force nếu thật sự muốn ghi đè.", file=sys.stderr)
        return 2
    df = pd.read_csv(args.file, encoding="utf-8", dtype=str, keep_default_na=False)
    rep = agreement_report(df, cfg)
    if not rep["meets_kappa_min"] and not args.ignore_kappa:
        print(f"DỪNG: kappa={rep['kappa_3class']} < {cfg['kappa_min']}. Sửa tiêu chuẩn và gán lại, không chia gold.", file=sys.stderr)
        return 2
    seed = int(load_config("base")["seed"])
    dev, test = split_gold(df, cfg, seed)
    for o, d in zip(outs, (dev, test)):
        o.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(o, index=False, encoding="utf-8")
    counts = {name: d["label"].value_counts().to_dict() for name, d in (("dev", dev), ("test", test))}
    print(f"Written: {outs[0]} ({len(dev)}), {outs[1]} ({len(test)}); phân bố nhãn: {counts}")
    if not args.no_report:
        out = write_report(cfg["reports"]["split"], {"n_dev": len(dev), "n_test": len(test), "label_counts": counts,
                                                       "kappa_3class": rep["kappa_3class"],
                                                       "kappa_ignored": bool(args.ignore_kappa)},
                           meta={"dataset": "gold", "split": "dev/test", "synthetic": False})
        print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
