"""Tạo file cần gán nhãn cho test vàng (Slice 1.4) từ một nguồn mạng xã hội thật BẠN CÓ QUYỀN DÙNG.

Chạy: python scripts/make_gold_template.py --source <file.csv> [--text-col text] [--n 600]
- Lấy mẫu ngẫu nhiên có seed, loại câu rỗng/trùng và câu trùng với ViHOS (kể cả biến thể không dấu).
- Chỉ giữ cột văn bản (bỏ mọi cột khác như tên người dùng), id là băm của văn bản.
- KHÔNG ghi đè file đã có (có thể chứa nhãn bạn đã gán) trừ khi dùng --force.
- Không kiểm tra trùng với VOZ-HSD (quá lớn): đừng dùng VOZ làm nguồn.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import load_vihos_raw  # noqa: E402
from src.data.preprocess import dedup_key, loose_key  # noqa: E402
from src.moderation.annotation import build_template  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("gold")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="CSV nguồn (UTF-8) có cột văn bản")
    p.add_argument("--text-col", default=cfg["columns"]["text"])
    p.add_argument("--n", type=int, default=cfg["n_to_label"])
    p.add_argument("--out", default=str(ROOT / cfg["paths"]["to_label"]))
    p.add_argument("--force", action="store_true", help="cho phép ghi đè file đầu ra đã có")
    p.add_argument("--no-vihos-check", action="store_true", help="bỏ kiểm tra trùng với ViHOS (không khuyến nghị)")
    args = p.parse_args(argv)

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"Từ chối: {out} đã tồn tại (có thể chứa nhãn đã gán). Dùng --force nếu thật sự muốn ghi đè.", file=sys.stderr)
        return 2
    source = pd.read_csv(args.source, encoding="utf-8")
    forbidden, forbidden_loose = set(), set()
    if not args.no_vihos_check:
        vihos = load_vihos_raw()["text"]
        forbidden, forbidden_loose = set(vihos.map(dedup_key)), set(vihos.map(loose_key))
    seed = int(load_config("base")["seed"])
    df, stats = build_template(source, args.text_col, args.n, seed, forbidden, forbidden_loose)
    if df.empty:
        print("Không còn câu nào sau khi lọc.", file=sys.stderr)
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Written: {out}")
    print(stats)
    if stats["n_selected"] < stats["n_requested"]:
        print(f"CẢNH BÁO: chỉ chọn được {stats['n_selected']}/{stats['n_requested']} câu.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
