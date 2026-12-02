"""Retrain một lệnh: ViHOS train + nhãn phản hồi -> gói ứng viên trong models/registry/ (Slice 4.2).

Chạy: python tasks.py retrain [--demo] [--feedback FILE ...]
Mặc định lấy mọi file xuất thật (không demo) trong data/processed/feedback/. Không có file nào vẫn chạy
(tái lập baseline, số nhãn phản hồi = 0). Kết quả trên VAL ghi results/retrain_<id>.json; --demo -> smoke.
Ứng viên KHÔNG tự thành bản đang dùng.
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
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.feedback import gold_files  # noqa: E402
from src.moderation.registry import BundleError  # noqa: E402
from src.moderation.retrain import RetrainError, run_retrain  # noqa: E402


def load_tfidf_cfg() -> dict:
    return load_config("tfidf")


def default_exports(folder: Path, demo: bool) -> list[Path]:
    """File xuất thật; thêm file demo khi demo=True. File thiếu manifest vẫn được trả để báo lỗi rõ."""
    out = []
    for path in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        manifest = path.with_suffix(".manifest.json")
        try:
            is_demo = bool(json.loads(manifest.read_text(encoding="utf-8")).get("demo"))
        except (OSError, ValueError):
            is_demo = False
        if demo or not is_demo:
            out.append(path)
    return out


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("feedback")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feedback", nargs="*", help="file xuất cụ thể (mặc định: mọi file trong --feedback-dir)")
    p.add_argument("--feedback-dir", default=str(ROOT / cfg["output_dir"]))
    p.add_argument("--registry", default=str(ROOT / cfg["registry_dir"]))
    p.add_argument("--demo", action="store_true", help="cho phép file demo; kết quả vào results/smoke/")
    a = p.parse_args(argv)
    paths = [Path(f) for f in a.feedback] if a.feedback is not None else default_exports(Path(a.feedback_dir), a.demo)
    try:
        splits, _ = build_vihos_splits()
        result = run_retrain(splits, paths, gold_files(), Path(a.registry), demo=a.demo, tfidf_cfg=load_tfidf_cfg())
    except (RetrainError, BundleError, FileNotFoundError, ValueError) as e:
        print(f"RETRAIN LỖI: {e}", file=sys.stderr)
        return 1
    m = result["metrics"]
    if not result["created"]:
        print(f"Gói đã có, không train lại: {result['path']}")
        return 0
    out = write_report(f"retrain_{m['bundle_id']}", m, meta={
        "dataset": "vihos+feedback", "split": "val", "synthetic": bool(a.demo), "model": m["bundle_id"]})
    print(f"Ứng viên: {result['path']} (nhãn phản hồi thêm vào train: {m['data']['n_feedback_added']})")
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
