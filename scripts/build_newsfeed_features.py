"""Tạo bảng feature point-in-time và chia train/val/test theo thời gian từ dữ liệu MÔ PHỎNG (Slice 4.5).

Chạy: python scripts/build_newsfeed_features.py   (sau scripts/build_newsfeed_data.py)
Ghi <data>/features/*.parquet + manifest; thống kê vào results/smoke/.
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
from src.moderation.evaluate import write_report  # noqa: E402
from src.newsfeed.features import FEATURES, LABELS, build_features, load_observable, time_split  # noqa: E402


def load_cfg() -> dict:
    return load_config("newsfeed")


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_cfg()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / cfg["output_dir"]))
    a = p.parse_args(argv)
    data_dir = Path(a.data)
    try:
        data, source = load_observable(data_dir)
        if source["config"]["sim"] != cfg["sim"]:
            raise ValueError("cấu hình sim đã đổi so với dữ liệu; chạy lại scripts/build_newsfeed_data.py")
        splits, stats = time_split(build_features(data, cfg), cfg)
    except ValueError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    out = data_dir / "features"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in splits.items():
        table.to_parquet(out / f"{name}.parquet", index=False)
    manifest = {"synthetic": True, "dataset": "newsfeed_sim", "features": list(FEATURES), "labels": list(LABELS),
                "config": cfg["features"], "source_sha256": source["sha256"], **stats}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = write_report("newsfeed_features_stats", {**stats, "n_features": len(FEATURES)},
                          meta={"dataset": "newsfeed_sim", "split": "time", "synthetic": True})
    print(f"Feature MÔ PHỎNG: {out}")
    print(f"Written: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
