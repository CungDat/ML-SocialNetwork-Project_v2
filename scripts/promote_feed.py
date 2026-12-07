"""Xem thông tin và kích hoạt (hoặc rollback) mô hình newsfeed live (G4).

python tasks.py promote-feed <id>             # chỉ in thông tin, không đổi gì
python tasks.py promote-feed <id> --yes       # kích hoạt ứng viên <id>
python tasks.py promote-feed --rollback --yes # quay lại bản trước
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
from src.newsfeed import live_registry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    live_cfg = load_config("recommendation")["live"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle_id", nargs="?")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--rollback", action="store_true")
    p.add_argument("--registry", default=str(ROOT / live_cfg["registry_dir"]))
    a = p.parse_args(argv)

    reg = Path(a.registry)
    if bool(a.bundle_id) == a.rollback:
        print("Cần đúng một trong hai: <id> hoặc --rollback.", file=sys.stderr)
        return 2
    try:
        if a.rollback:
            if not a.yes:
                print(f"Đang dùng: {live_registry.active_id(reg) or 'chưa có mô hình live'}. Thêm --yes để quay lại.")
                return 0
            now = live_registry.rollback(reg)
            print(f"Đã quay lại: {now or 'chưa có mô hình live (dùng heuristic)'}. Khởi động lại service để nạp.")
            return 0

        manifest = live_registry.verify_candidate(reg, a.bundle_id)
        folder = live_registry.candidate_dir(reg, a.bundle_id)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        current = live_registry.active_id(reg)
        print(f"Ứng viên: {a.bundle_id} | Đang dùng: {current or 'chưa có (heuristic)'}")
        print(f"Dữ liệu: sessions={metrics.get('n_sessions')}, clicks={metrics.get('n_clicks')}, users={metrics.get('n_users')}")
        print(f"Chỉ số val: {json.dumps(metrics.get('val', {}), ensure_ascii=False)}")
        if not a.yes:
            print("Chưa đổi gì. Thêm --yes để kích hoạt.")
            return 0
        live_registry.activate(reg, a.bundle_id)
        print(f"Đã kích hoạt {manifest['bundle_id']}. Khởi động lại service để nạp.")
        return 0
    except (live_registry.LiveRegistryError, OSError, ValueError) as e:
        print(f"PROMOTE-FEED LỖI: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
