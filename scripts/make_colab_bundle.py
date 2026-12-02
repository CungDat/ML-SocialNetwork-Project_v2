"""Đóng gói mã cần để train PhoBERT trên Colab khi chưa có remote git.

Chạy: python scripts/make_colab_bundle.py   -> models/colab_bundle.zip (git-ignored)
Gói chỉ gồm src/*.py, configs/*.yaml, scripts/calibrate.py, requirements, và PROVENANCE.json (commit + dirty)
để kết quả sinh trên Colab vẫn truy về đúng commit. KHÔNG chứa dữ liệu, mô hình, kết quả hay file bí mật.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import PROVENANCE_FILE, git_info  # noqa: E402

PATTERNS = ("src/**/*.py", "configs/*.yaml", "scripts/calibrate.py", "requirements.txt", "requirements-train.txt")


def bundle_files(root: Path) -> list[Path]:
    files = sorted({p for pat in PATTERNS for p in root.glob(pat) if p.is_file()})
    if not files:
        raise FileNotFoundError(f"Không tìm thấy mã trong {root}")
    return files


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "models" / "colab_bundle.zip"))
    p.add_argument("--allow-dirty", action="store_true", help="cho phép đóng gói mã chưa commit")
    args = p.parse_args(argv)

    state = git_info()
    if state["git_dirty"] is not False and not args.allow_dirty:
        print("Từ chối: mã chưa commit sạch hoặc không có git. Commit trước, hoặc dùng --allow-dirty.", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance = {"git_commit": state["git_commit"], "git_dirty": state["git_dirty"],
                  "created_at": datetime.now(timezone.utc).isoformat()}
    files = bundle_files(ROOT)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
        z.writestr(PROVENANCE_FILE, json.dumps(provenance, indent=2))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"Written: {out} ({len(files)} files + {PROVENANCE_FILE}, {out.stat().st_size} bytes)")
    print(f"sha256: {digest}")
    print(f"commit: {state['git_commit'][:12]} dirty: {state['git_dirty']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
