"""Đánh giá newsfeed trên dữ liệu MÔ PHỎNG: baseline, LambdaMART, trần tham chiếu -> results/simulated/.

Chạy: python scripts/eval_newsfeed.py   (sau build_newsfeed_data.py và build_newsfeed_features.py)
Từ chối khi cấu hình chưa được người dùng duyệt (mã 2). Baseline tốt nhất và tham số mô hình chọn trên val.
Mô hình được lưu vào <data>/models/ (git-ignore).
--robustness: nhiều seed bộ sinh (sinh trong bộ nhớ), bootstrap theo phiên và ablation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.newsfeed.baselines import SYSTEMS  # noqa: E402
from src.newsfeed.evaluate import NotApproved, check_approved, evaluate_scores, render_table  # noqa: E402
from src.newsfeed.features import FEATURES, load_observable  # noqa: E402
from src.newsfeed.oracle import load_latent, oracle_scores  # noqa: E402
from src.newsfeed.ranker import train_ranker  # noqa: E402
from src.newsfeed.robustness import aggregate, render_robustness, run_seed  # noqa: E402

SPLITS = ("val", "test")
ORACLE = "oracle_reference"


def load_cfg() -> dict:
    return load_config("newsfeed")


def load_splits(data_dir: Path, cfg: dict) -> tuple[dict, dict]:
    """Chỉ nhận feature được tạo từ đúng dữ liệu và cấu hình hiện tại."""
    _, source = load_observable(data_dir)
    folder = data_dir / "features"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("synthetic") is not True or manifest["source_sha256"] != source["sha256"]
            or manifest["config"] != cfg["features"] or manifest["features"] != list(FEATURES)
            or source["config"]["sim"] != cfg["sim"] or source["config"]["behaviour"] != cfg["behaviour"]):
        raise ValueError("dữ liệu hoặc feature không khớp cấu hình hiện tại; chạy lại hai script build_newsfeed_*")
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("train", *SPLITS)}, source


def save_ranker(ranker, data_dir: Path, meta: dict) -> None:
    folder = data_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ranker.txt").write_bytes(ranker.model.model_to_string().encode("utf-8"))
    (folder / "ranker.json").write_bytes(json.dumps(
        {**meta, "features": list(FEATURES), "params": ranker.params, "rounds": ranker.rounds},
        indent=2).encode("utf-8"))


def _oracle(world: dict):
    return lambda table, cfg, seed: oracle_scores(table, world["observable"], world["latent"], cfg)


def robustness(cfg: dict, seed: int, frozen: str) -> Path:
    runs = []
    for s in cfg["robustness"]["seeds"]:
        runs.append(run_seed(cfg, s, _oracle))
        print(f"seed {s} xong", flush=True)
    metrics = {"summary": aggregate(runs, cfg), "runs": runs, "ablation_groups": cfg["robustness"]["ablation_groups"]}
    path = write_report("newsfeed_robustness", metrics, meta={
        "dataset": "newsfeed_sim", "split": "test", "synthetic": True, "simulated_report": True,
        "sim_seed": seed, "sim_seeds": cfg["robustness"]["seeds"], "frozen_sha256": frozen})
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    table = path.parent / "newsfeed_robustness.md"
    table.write_text(render_robustness(metrics, meta), encoding="utf-8")
    print(f"Written (MÔ PHỎNG): {path}\nWritten (MÔ PHỎNG): {table}")
    return path


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_cfg()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / cfg["output_dir"]))
    p.add_argument("--robustness", action="store_true")
    a = p.parse_args(argv)
    seed = int(load_config("base")["seed"])
    try:
        frozen = check_approved(cfg, seed)
        if a.robustness:
            robustness(cfg, seed, frozen)
            return 0
        splits, source = load_splits(Path(a.data), cfg)
        if source["seed"] != seed:
            raise ValueError("seed của dữ liệu khác seed hiện tại")
        ranker = train_ranker(splits["train"], splits["val"], cfg, seed)
        observable, _ = load_observable(Path(a.data))
        latent = load_latent(Path(a.data), source)
        systems = {**SYSTEMS, "lambdamart": lambda t, c, s: ranker.predict(t),
                   ORACLE: lambda t, c, s: oracle_scores(t, observable, latent, c)}
        results = {name: evaluate_scores(splits[name], cfg, seed, systems) for name in SPLITS}
        key = f"ndcg@{cfg['metrics']['ndcg_k']}"
        best = max((s for s in SYSTEMS if s != "random"), key=lambda s: results["val"][s][key])
        metrics = {
            "splits": results, "best_baseline_on_val": best, "primary_metric": key,
            "lambdamart_minus_best_baseline": {n: results[n]["lambdamart"][key] - results[n][best][key]
                                               for n in SPLITS},
            "ranker": {"params": ranker.params, "rounds": ranker.rounds, "trials": ranker.trials,
                       "importance_gain": ranker.importance(), "train_rows": int(len(splits["train"]))},
        }
        path = write_report("newsfeed_ranking", metrics, meta={
            "dataset": "newsfeed_sim", "split": "val+test", "synthetic": True, "simulated_report": True,
            "sim_seed": seed, "frozen_sha256": frozen, "source_sha256": source["sha256"]})
        save_ranker(ranker, Path(a.data), {"synthetic": True, "sim_seed": seed, "frozen_sha256": frozen,
                                           "source_sha256": source["sha256"]})
    except NotApproved as e:
        print(e, file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    table = path.parent / "newsfeed_comparison.md"
    table.write_text(render_table(metrics, meta), encoding="utf-8")
    print(f"Written (MÔ PHỎNG): {path}\nWritten (MÔ PHỎNG): {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
