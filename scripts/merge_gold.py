"""Ghép bảng của hai người gán vào data/gold/to_label.csv.

Chạy: python tasks.py merge-gold   (rồi python scripts/kappa.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation import labeling  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default=str(ROOT / load_config("gold")["paths"]["to_label"]))
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    try:
        merged = labeling.merge(Path(a.file), force=a.force)
    except ValueError as e:
        print(f"CHƯA GHÉP: {e}", file=sys.stderr)
        return 1
    print(f"Đã ghép {len(merged)} câu; bất đồng: {len(labeling.disagreements(merged))}. "
          "Tiếp theo: python scripts/kappa.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
