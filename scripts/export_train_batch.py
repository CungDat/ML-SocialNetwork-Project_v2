"""Nhãn người gán cho đợt train (make_train_batch.py) -> file phản hồi để `python tasks.py retrain` dùng.

Chạy: python scripts/export_train_batch.py [--annotator a]   rồi   python tasks.py retrain
Chỉ xuất câu đã gán (gán dở vẫn dùng được). Mỗi người một file cố định, xuất lại thì thay file cũ, để nhãn
đã sửa không bị retrain coi là mâu thuẫn. Phản hồi chỉ vào train; retrain tự loại câu trùng val/test/gold.
Các câu được chọn theo điểm mô hình: không dùng để đánh giá.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation import labeling  # noqa: E402


def export_batch(template: Path, who: str, out_dir: Path) -> Path:
    sheet = labeling.load_sheet(template, who)
    done = sheet[sheet["label"] != ""]
    if not len(done):
        raise ValueError(f"người {who} chưa gán câu nào trong {Path(template).name}")
    unknown = sorted(set(done["label"]) - set(load_config("gold")["labels"]))
    if unknown:
        raise ValueError(f"nhãn không biết: {unknown}")
    labelled_at = datetime.fromtimestamp(labeling.sheet_path(template, who).stat().st_mtime, timezone.utc).isoformat()
    records = [{"case_id": -(position + 1), "text": row.text, "moderation_label": row.label,
                "reviewed_at": labelled_at}  # case_id âm: không trùng id review của service
               for position, row in zip(done.index, done.itertuples())]
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"train-batch-{who}.jsonl"
    path.write_bytes(body)
    counts = done["label"].value_counts()
    manifest = {"file": path.name, "sha256": hashlib.sha256(body).hexdigest(), "demo": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "stats": {"n_output": len(records), "label_counts": {k: int(v) for k, v in sorted(counts.items())}},
                "selection_bias": "Câu được chọn một phần theo điểm mô hình; chỉ để train."}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    return path


def main() -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotator", default="a", choices=labeling.ANNOTATORS)
    a = p.parse_args()
    try:
        path = export_batch(ROOT / load_config("gold")["train_batch"]["to_label"], a.annotator,
                            ROOT / load_config("feedback")["output_dir"])
    except ValueError as e:
        print(f"XUẤT LỖI: {e}", file=sys.stderr)
        return 1
    stats = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))["stats"]
    print(f"Written: {path} ({stats['n_output']} câu, {stats['label_counts']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
