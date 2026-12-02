"""Sinh dữ liệu newsfeed MÔ PHỎNG (Slice 4.4).

Chạy: python scripts/build_newsfeed_data.py [--out THƯ_MỤC]
Ghi parquet + manifest vào data/_synthetic_do_not_report/newsfeed/ (git-ignore); thống kê vào results/smoke/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.newsfeed.simulate import save, simulate  # noqa: E402


def load_sim_config() -> dict:
    return load_config("newsfeed")


def stats(world: dict, manifest: dict) -> dict:
    o = world["observable"]
    imp, events = o["impressions"], o["events"]
    per_type = events["type"].value_counts()
    return {
        "rows": manifest["rows"],
        "n_sessions": int(imp["session_id"].nunique()),
        "n_viewers": int(imp["user_id"].nunique()),
        "click_rate": float(per_type.get("click", 0) / max(len(imp), 1)),
        "like_per_click": float(per_type.get("like", 0) / max(per_type.get("click", 0), 1)),
        "comment_per_click": float(per_type.get("comment", 0) / max(per_type.get("click", 0), 1)),
        "sha256": manifest["sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_sim_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / cfg["output_dir"]))
    a = p.parse_args(argv)
    seed = int(load_config("base")["seed"])
    world = simulate(cfg, seed)
    manifest = save(world, Path(a.out), cfg, seed)
    out = write_report("newsfeed_sim_stats", stats(world, manifest),
                       meta={"dataset": "newsfeed_sim", "split": "all", "synthetic": True})
    print(f"Dữ liệu MÔ PHỎNG: {a.out}")
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
