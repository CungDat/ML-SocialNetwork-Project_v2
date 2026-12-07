"""Đánh giá kịch bản phục vụ newsfeed trên dữ liệu MÔ PHỎNG -> results/simulated/newsfeed_serving.json.

Chạy: python scripts/eval_newsfeed_serving.py  (sau build_newsfeed_data.py và eval_newsfeed.py)
Từ chối khi cấu hình chưa được người dùng duyệt (mã 2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.recommendation.factory import load_model  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.newsfeed.evaluate import NotApproved, check_approved  # noqa: E402
from src.newsfeed.features import load_observable  # noqa: E402
from src.newsfeed.oracle import load_latent, oracle_scores  # noqa: E402
from src.newsfeed.serving_eval import evaluate_serving, render_serving_table  # noqa: E402


def load_cfg() -> dict:
    return load_config("newsfeed")


def load_base_seed() -> int:
    return int(load_config("base")["seed"])


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_cfg()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / cfg["output_dir"]))
    a = p.parse_args(argv)
    seed = load_base_seed()
    try:
        frozen = check_approved(cfg, seed)
        data_dir = Path(a.data)
        observable, source = load_observable(data_dir)
        if source["seed"] != seed:
            raise ValueError("seed của dữ liệu khác seed hiện tại")
        latent = load_latent(data_dir, source)
        model = load_model(data_dir, source["sha256"])
        if model is None:
            raise ValueError("chưa có mô hình xếp hạng hợp lệ; chạy scripts/eval_newsfeed.py trước")
        rec_cfg = load_config("recommendation")
        metrics = evaluate_serving(observable, latent, cfg, rec_cfg, model, oracle_scores, seed=seed)
        path = write_report("newsfeed_serving", metrics, meta={
            "dataset": "newsfeed_sim", "split": "serving_as_of", "synthetic": True, "simulated_report": True,
            "sim_seed": seed, "frozen_sha256": frozen, "source_sha256": source["sha256"],
        })
    except NotApproved as e:
        print(e, file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    table = path.parent / "newsfeed_serving.md"
    table.write_text(render_serving_table(metrics, meta), encoding="utf-8")
    print(f"Written (MÔ PHỎNG): {path}\nWritten (MÔ PHỎNG): {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
