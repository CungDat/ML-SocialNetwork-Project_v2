"""Che dữ liệu cá nhân trong DB moderation: thay text của case đã đóng quá N ngày bằng [REDACTED],
ghi redacted_at, giữ nguyên text_sha256 cùng nhật ký decisions/reviews.

Mặc định tắt (configs/service.yaml: retention.enabled = false).
Chạy thử không sửa dữ liệu:  python tasks.py redact --dry-run [--days 90] [--db var/moderation.sqlite3]
Chạy thật:                   python tasks.py redact --enable [--days 90] [--db var/moderation.sqlite3]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from services.moderation.store import Store, StoreError  # noqa: E402


def main(argv: list[str] | None = None, clock: Callable[[], float] = time.time) -> int:
    setup_utf8()
    cfg = load_config("service")
    ret = cfg["retention"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(ROOT / cfg["db"]["path"]), help="đường dẫn file SQLite moderation")
    parser.add_argument("--days", type=float, default=float(ret["redact_after_days"]),
                        help="chỉ che case đã đóng quá số ngày này (> 0)")
    parser.add_argument("--dry-run", action="store_true", help="chỉ đếm số case đủ điều kiện, không sửa DB")
    parser.add_argument("--enable", action="store_true", help="cho phép chạy ngay cả khi retention.enabled=false")
    args = parser.parse_args(argv)

    if not math.isfinite(args.days) or args.days <= 0:
        print("LỖI: --days phải là số hữu hạn > 0.", file=sys.stderr)
        return 1

    if not args.dry_run and not (ret["enabled"] or args.enable):
        print("Từ chối: chế độ che dữ liệu cá nhân đang tắt (configs/service.yaml: retention.enabled=false). "
              "Đặt retention.enabled: true, thêm --enable, hoặc dùng --dry-run.", file=sys.stderr)
        return 2

    db_path = Path(args.db)
    if args.dry_run and not db_path.exists():
        print(f"dry-run: 0 case sẽ được che (chưa có file DB {db_path}).")
        return 0

    try:
        store = Store(db_path, clock=clock, busy_timeout_s=cfg["db"]["busy_timeout_s"])
        result = store.redact_closed_cases(older_than_days=args.days, dry_run=args.dry_run)
    except (StoreError, ValueError, OSError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"dry-run: {result['matched']} case đã đóng quá {args.days:g} ngày sẽ được thay bằng [REDACTED].")
    else:
        print(f"Đã che {result['redacted']} case đã đóng quá {args.days:g} ngày ([REDACTED]).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
