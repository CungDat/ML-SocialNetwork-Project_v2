"""Độ tin cậy của kết quả newsfeed MÔ PHỎNG: nhiều seed bộ sinh, bootstrap theo phiên, ablation theo nhóm.

Mỗi seed là một thế giới mô phỏng mới với cùng cấu hình đã đóng băng. Baseline tốt nhất và tham số mô hình
chọn trên val của chính seed đó; test chỉ để báo cáo. Bootstrap lấy lại theo PHIÊN trong một seed: không tính
đến việc các phiên cùng người dùng có tương quan, nên khoảng có thể hẹp hơn thực tế.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.newsfeed.baselines import SYSTEMS
from src.newsfeed.features import FEATURES, build_features, time_split
from src.newsfeed.metrics import ranking_metrics
from src.newsfeed.ranker import train_ranker
from src.newsfeed.simulate import simulate

ORACLE = "oracle_reference"


def validate_robustness_config(cfg: dict) -> None:
    r = cfg["robustness"]
    seeds, groups = r["seeds"], r["ablation_groups"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("robustness.seeds cần ít nhất 2 seed khác nhau")
    if not r["bootstrap_samples"] >= 100 or not 0 < r["confidence"] < 1:
        raise ValueError("robustness: cần bootstrap_samples >= 100 và 0 < confidence < 1")
    used: list[str] = []
    for name, columns in groups.items():
        if not columns or set(columns) - set(FEATURES) or len(columns) >= len(FEATURES):
            raise ValueError(f"ablation_groups.{name}: cần một phần không rỗng, thật sự của FEATURES")
        used += columns
    if len(used) != len(set(used)):
        raise ValueError("ablation_groups: một feature không được nằm ở hai nhóm")


def paired_bootstrap(differences: np.ndarray, samples: int, confidence: float, seed: int) -> dict:
    d = np.asarray(differences, dtype=float)
    if not d.size or not np.isfinite(d).all():
        raise ValueError("cần chênh lệch hữu hạn theo phiên")
    rng = np.random.default_rng([seed, 3])
    means = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(samples)])
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return {"mean": float(d.mean()), "low": float(low), "high": float(high)}


def run_seed(cfg: dict, seed: int, oracle_factory: Callable) -> dict:
    """oracle_factory(world) -> hàm điểm của trần tham chiếu (do script đánh giá cung cấp)."""
    validate_robustness_config(cfg)
    r, m = cfg["robustness"], cfg["metrics"]
    k, key = m["ndcg_k"], f"ndcg@{m['ndcg_k']}"
    world = simulate(cfg, seed)
    splits, _ = time_split(build_features(world["observable"], cfg), cfg)
    ranker = train_ranker(splits["train"], splits["val"], cfg, seed)
    systems = {**SYSTEMS, "lambdamart": lambda t, c, s: ranker.predict(t), ORACLE: oracle_factory(world)}
    scored = {split: {name: ranking_metrics(splits[split], fn(splits[split], cfg, seed), k,
                                            tuple(m["recall_ks"]), seed) for name, fn in systems.items()}
              for split in ("val", "test")}
    best = max((s for s in SYSTEMS if s != "random"), key=lambda s: scored["val"][s][0][key])
    full = scored["test"]["lambdamart"][1]["ndcg"]

    def versus(other) -> dict:
        return paired_bootstrap((full - other).to_numpy(), r["bootstrap_samples"], r["confidence"], seed)

    ablation = {}
    for name, columns in r["ablation_groups"].items():
        kept = [f for f in FEATURES if f not in columns]
        reduced = train_ranker(splits["train"], splits["val"], cfg, seed, features=kept)
        summary, per = ranking_metrics(splits["test"], reduced.predict(splits["test"]), k,
                                       tuple(m["recall_ks"]), seed)
        ablation[name] = {"ndcg_without": summary[key], **versus(per["ndcg"])}  # đóng góp = đủ - bỏ nhóm
    return {
        "seed": seed, "best_baseline_on_val": best, "rounds": ranker.rounds, "params": ranker.params,
        "test": {name: value[0] for name, value in scored["test"].items()},
        "lambdamart_minus_best": versus(scored["test"][best][1]["ndcg"]),
        "ablation": ablation,
    }


def _spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def _contribution(items: list[dict]) -> dict:
    return {**_spread([i["mean"] for i in items]), "seeds_positive": sum(i["mean"] > 0 for i in items),
            "seeds_ci_above_zero": sum(i["low"] > 0 for i in items)}


def aggregate(runs: list[dict], cfg: dict) -> dict:
    names = list(runs[0]["test"])
    columns = [c for c in runs[0]["test"][names[0]] if not c.startswith("n_")]
    return {
        "n_seeds": len(runs), "confidence": cfg["robustness"]["confidence"],
        "primary_metric": f"ndcg@{cfg['metrics']['ndcg_k']}",
        "systems": {n: {c: _spread([r["test"][n][c] for r in runs]) for c in columns} for n in names},
        "lambdamart_minus_best": _contribution([r["lambdamart_minus_best"] for r in runs]),
        "ablation": {g: _contribution([r["ablation"][g] for r in runs]) for g in runs[0]["ablation"]},
    }


def render_robustness(result: dict, meta: dict) -> str:
    s, runs = result["summary"], result["runs"]
    key, n = s["primary_metric"], s["n_seeds"]
    level = f"{s['confidence']:.0%}"
    columns = list(next(iter(s["systems"].values())))
    lines = ["# Newsfeed - độ tin cậy trên dữ liệu MÔ PHỎNG", "",
             "Không nói gì về người dùng thật. Xem docs/data_cards/newsfeed_sim.md.",
             f"Mã: {str(meta['git_commit'])[:7]}. Cấu hình đóng băng: {meta['frozen_sha256'][:12]}. "
             f"Số seed: {n}. oracle_reference chỉ là trần tham chiếu.", "",
             f"## MÔ PHỎNG - test, trung bình ± độ lệch chuẩn qua {n} seed", "",
             "| Hệ thống | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{v[c]['mean']:.4f} ± {v[c]['sd']:.4f}" for c in columns) + " |"
              for name, v in s["systems"].items()]
    lines += ["", f"## MÔ PHỎNG - LambdaMART trừ baseline tốt nhất ({key}, test)", "",
              f"| Seed | baseline (chọn trên val) | chênh lệch | khoảng {level} theo phiên |", "|---|---|---|---|"]
    lines += [f"| {r['seed']} | {r['best_baseline_on_val']} | {r['lambdamart_minus_best']['mean']:+.4f} | "
              f"[{r['lambdamart_minus_best']['low']:+.4f}, {r['lambdamart_minus_best']['high']:+.4f}] |"
              for r in runs]
    d = s["lambdamart_minus_best"]
    lines += ["", f"Trung bình {d['mean']:+.4f} ± {d['sd']:.4f}; dương ở {d['seeds_positive']}/{n} seed; "
              f"khoảng nằm hẳn trên 0 ở {d['seeds_ci_above_zero']}/{n} seed.", "",
              f"## MÔ PHỎNG - ablation: đóng góp của từng nhóm feature ({key} đủ trừ khi bỏ nhóm, test)", "",
              "| Nhóm bỏ đi | đóng góp trung bình ± sd | seed dương | seed có khoảng trên 0 |", "|---|---|---|---|"]
    lines += [f"| {g} | {v['mean']:+.4f} ± {v['sd']:.4f} | {v['seeds_positive']}/{n} | "
              f"{v['seeds_ci_above_zero']}/{n} |"
              for g, v in sorted(s["ablation"].items(), key=lambda kv: -kv[1]["mean"])]
    lines += ["", "Nhóm feature trùng thông tin có thể bù cho nhau, nên đóng góp riêng không cộng lại thành tổng.", ""]
    return "\n".join(lines)
