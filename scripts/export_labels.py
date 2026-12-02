"""Xuất nhãn moderator từ service đang chạy thành tập phản hồi (Slice 4.1).

Chạy: đặt MODERATOR_TOKEN giống phía service, rồi  python scripts/export_labels.py [--url ...]
--demo: giữ cả review thử nghiệm; file mang chữ "demo", kết quả vào results/smoke/ (không dùng báo cáo).
Ghi data/processed/feedback/*.jsonl + manifest (git-ignore) và thống kê qua write_report. Không ghi đè file cũ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.feedback import build_feedback, forbidden_keys, validate_feedback_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402

SELECTION_BIAS = ("Chỉ nội dung từng vào hàng đợi moderator mới có nhãn (phần lớn do mô hình gắn cờ); "
                  "phân bố nhãn không đại diện. Không dùng làm tập đánh giá.")


class ExportFailed(RuntimeError):
    pass


def gold_files() -> list[Path]:
    paths = load_config("gold")["paths"]
    return [ROOT / paths[k] for k in ("to_label", "dev", "test")]


def fetch_reviews(client, token: str, page_size: int) -> list[dict]:
    rows, after = [], 0
    while after is not None:
        r = client.get("/export/labels", params={"after": after, "limit": page_size},
                       headers={"Authorization": f"Bearer {token}"})
        if r.status_code != 200:
            raise ExportFailed(f"/export/labels trả {r.status_code}")
        page = r.json()
        rows += page["items"]
        after = page["next_after"]
    return rows


def _new_path(folder: Path, stem: str) -> Path:
    for i in range(1000):
        path = folder / f"{stem}{f'-{i}' if i else ''}.jsonl"
        try:
            path.open("x").close()  # giữ chỗ, không bao giờ ghi đè
            return path
        except FileExistsError:
            continue
    raise ExportFailed(f"không tạo được file mới trong {folder}")


def export(client, token: str, out_dir: Path, demo: bool = False) -> Path:
    cfg = load_config("feedback")
    validate_feedback_config(cfg, load_policy())
    data_cfg = load_config("data")
    rows = fetch_reviews(client, token, cfg["page_size"])
    splits, _ = build_vihos_splits()
    exact, loose, sources = forbidden_keys(splits, gold_files(), load_config("gold")["columns"]["text"],
                                           data_cfg["preprocess"])
    df, stats = build_feedback(rows, cfg, data_cfg, exact, loose, demo=demo)

    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = _new_path(out_dir, f"feedback-{'demo-' if demo else ''}{now:%Y%m%dT%H%M%SZ}")
    body = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in df.to_dict(orient="records"))
    path.write_bytes(body.encode("utf-8"))
    manifest = {
        "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "created_at": now.isoformat(),
        "demo": bool(demo), "stats": stats, "excluded_eval_sources": sources, "selection_bias": SELECTION_BIAS,
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    write_report(cfg["report_name"], {**stats, "excluded_eval_sources": sources, "dataset_sha256": manifest["sha256"]},
                 meta={"dataset": "moderator_feedback", "split": "train_candidate", "synthetic": bool(demo),
                       "selection_bias": SELECTION_BIAS})
    return path


def main() -> int:
    setup_utf8()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--demo", action="store_true")
    a = parser.parse_args()
    import httpx

    token_env = load_config("service")["auth"]["token_env"]
    token = os.environ.get(token_env, "")
    if not token:
        print(f"Đặt biến môi trường {token_env} giống phía service.", file=sys.stderr)
        return 2
    try:
        with httpx.Client(base_url=a.url, timeout=30) as client:
            path = export(client, token, ROOT / load_config("feedback")["output_dir"], demo=a.demo)
    except (ExportFailed, httpx.HTTPError, ValueError) as e:
        print(f"XUẤT LỖI: {e}", file=sys.stderr)
        return 1
    print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
