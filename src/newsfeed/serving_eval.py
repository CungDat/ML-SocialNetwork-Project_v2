"""Đánh giá newsfeed đúng kịch bản phục vụ trên dữ liệu MÔ PHỎNG.

Khác với đánh giá offline (chỉ xếp lại 10 bài đã hiển thị trong log), kịch bản phục vụ lấy đúng
toàn bộ ứng viên mà RecommendationService sinh cho từng người dùng tại mốc `as_of` mặc định,
chọn top-k bằng từng hệ thống rồi đo trên mức hấp dẫn thật theo bộ mô phỏng `sigmoid(oracle_scores)`
(KHÔNG phải CTR thật) cùng các chỉ số đa dạng và độ mới.

Module này KHÔNG import `src.newsfeed.oracle`; hàm oracle được truyền vào từ script đánh giá.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from services.recommendation.service import RecommendationService, apply_diversity_caps
from src.newsfeed.baselines import SYSTEMS

SYSTEMS_ORDER = (
    "random",
    "newest",
    "popular",
    "heuristic",
    "lambdamart",
    "lambdamart_diverse",
    "oracle_reference",
)
BASELINES = ("newest", "popular", "heuristic")


def validate_serving_eval_config(cfg: dict) -> None:
    se = cfg.get("serving_eval")
    if not isinstance(se, dict):
        raise ValueError("thiếu mục serving_eval trong configs/newsfeed.yaml")
    checks = {
        "k >= 1": type(se.get("k")) is int and se["k"] >= 1,
        "max_per_author >= 1": type(se.get("max_per_author")) is int and se["max_per_author"] >= 1,
        "max_per_topic >= 1": type(se.get("max_per_topic")) is int and se["max_per_topic"] >= 1,
        "bootstrap_samples >= 10": type(se.get("bootstrap_samples")) is int and se["bootstrap_samples"] >= 10,
        "0 < confidence < 1": isinstance(se.get("confidence"), (int, float)) and 0 < se["confidence"] < 1,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"serving_eval config sai: {failed}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def paired_bootstrap_ci(deltas: np.ndarray, n_samples: int, confidence: float, seed: int) -> dict:
    arr = np.asarray(deltas, dtype=float)
    if len(arr) == 0:
        raise ValueError("cần ít nhất 1 người dùng để tính bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_samples, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "confidence": float(confidence),
        "n_samples": int(n_samples),
        "n_users": int(len(arr)),
    }


def _select_top_k(post_ids: list[int], scores: np.ndarray, k: int) -> list[int]:
    order = sorted(range(len(post_ids)), key=lambda i: (-float(scores[i]), post_ids[i]))
    return order[:k]


def _select_diverse_top_k(post_ids: list[int], scores: np.ndarray, author_of: dict,
                          topic_of: dict, max_per_author: int, max_per_topic: int, k: int) -> list[int]:
    items = [(False, -float(scores[i]), post_ids[i], float(scores[i]), False) for i in range(len(post_ids))]
    items.sort()
    chosen = apply_diversity_caps(items, author_of, topic_of, max_per_author, max_per_topic, k)
    idx_of = {pid: i for i, pid in enumerate(post_ids)}
    return [idx_of[row[2]] for row in chosen]


def evaluate_serving(observable: dict, latent: dict, cfg: dict, rec_cfg: dict,
                     model, oracle_fn, seed: int, as_of: int | None = None) -> dict:
    """Đánh giá kịch bản phục vụ trên tập ứng viên thật mà RecommendationService sinh cho mỗi user."""
    validate_serving_eval_config(cfg)
    if model is None:
        raise ValueError("cần mô hình LambdaMART hợp lệ để đánh giá kịch bản phục vụ")

    se = cfg["serving_eval"]
    k = se["k"]
    max_author, max_topic = se["max_per_author"], se["max_per_topic"]
    svc = RecommendationService(observable, cfg, rec_cfg, model, as_of=as_of)
    now = svc.as_of
    rng = np.random.default_rng(seed)

    user_ids = sorted(int(u) for u in observable["users"]["user_id"].tolist())
    per_user: dict[str, dict[str, list[float]]] = {
        name: {
            "mean_simulated_attractiveness": [],
            "distinct_authors": [],
            "distinct_topics": [],
            "friend_ratio": [],
            "mean_post_age_h": [],
        }
        for name in SYSTEMS_ORDER
    }
    candidate_counts: list[int] = []
    skipped = 0

    for uid in user_ids:
        cands = svc._generated(uid, now)
        if not cands:
            skipped += 1
            continue
        candidate_counts.append(len(cands))
        feat_df = svc.features(uid, cands, now)
        meta_df = pd.DataFrame({
            "user_id": np.full(len(cands), uid, dtype="int64"),
            "post_id": np.asarray(cands, dtype="int64"),
            "shown_at": np.full(len(cands), now, dtype="int64"),
        })
        oracle_logits = np.asarray(oracle_fn(meta_df, observable, latent, cfg), dtype=float)
        oracle_probs = _sigmoid(oracle_logits)
        lm_scores = np.asarray(model.predict(feat_df), dtype=float)
        friends = svc.state.friends.get(uid, set())

        selections = {
            "random": _select_top_k(cands, rng.random(len(cands)), k),
            "newest": _select_top_k(cands, SYSTEMS["newest"](feat_df, cfg, seed), k),
            "popular": _select_top_k(cands, SYSTEMS["popular"](feat_df, cfg, seed), k),
            "heuristic": _select_top_k(cands, SYSTEMS["heuristic"](feat_df, cfg, seed), k),
            "lambdamart": _select_top_k(cands, lm_scores, k),
            "lambdamart_diverse": _select_diverse_top_k(
                cands, lm_scores, svc.state.author_of, svc.state.topic_of, max_author, max_topic, k
            ),
            "oracle_reference": _select_top_k(cands, oracle_logits, k),
        }

        for name, picked_idx in selections.items():
            picked_posts = [cands[i] for i in picked_idx]
            authors = [svc.state.author_of[p] for p in picked_posts]
            topics = [svc.state.topic_of[p] for p in picked_posts]
            ages_h = [(now - svc.state.created_of[p]) / 3600.0 for p in picked_posts]
            per_user[name]["mean_simulated_attractiveness"].append(float(np.mean(oracle_probs[picked_idx])))
            per_user[name]["distinct_authors"].append(float(len(set(authors))))
            per_user[name]["distinct_topics"].append(float(len(set(topics))))
            per_user[name]["friend_ratio"].append(float(np.mean([a in friends for a in authors])))
            per_user[name]["mean_post_age_h"].append(float(np.mean(ages_h)))

    if not candidate_counts:
        raise ValueError("không có người dùng nào có ứng viên tại thời điểm as_of")

    summary = {
        name: {metric: float(np.mean(vals)) for metric, vals in mdict.items()}
        for name, mdict in per_user.items()
    }
    best_baseline = max(BASELINES, key=lambda b: summary[b]["mean_simulated_attractiveness"])
    lm_arr = np.asarray(per_user["lambdamart"]["mean_simulated_attractiveness"], dtype=float)
    base_arr = np.asarray(per_user[best_baseline]["mean_simulated_attractiveness"], dtype=float)
    div_arr = np.asarray(per_user["lambdamart_diverse"]["mean_simulated_attractiveness"], dtype=float)

    return {
        "as_of": int(now),
        "k": int(k),
        "diversity_caps": {"max_per_author": int(max_author), "max_per_topic": int(max_topic)},
        "n_users_evaluated": int(len(candidate_counts)),
        "n_users_skipped": int(skipped),
        "mean_candidates_per_user": float(np.mean(candidate_counts)),
        "metric_notes": {
            "mean_simulated_attractiveness": (
                "Mức hấp dẫn thật theo bộ mô phỏng (trung bình sigmoid(oracle_scores) trên top-k), "
                "KHÔNG phải CTR thật của người dùng."
            ),
        },
        "systems": summary,
        "best_baseline": best_baseline,
        "lambdamart_minus_best_baseline": paired_bootstrap_ci(
            lm_arr - base_arr, se["bootstrap_samples"], se["confidence"], seed
        ),
        "lambdamart_diverse_minus_lambdamart": paired_bootstrap_ci(
            div_arr - lm_arr, se["bootstrap_samples"], se["confidence"], seed + 1
        ),
    }


def render_serving_table(metrics: dict, meta: dict) -> str:
    lines = [
        "# Đánh giá kịch bản phục vụ newsfeed (DỮ LIỆU MÔ PHỎNG)",
        "",
        "> **Lưu ý:** Kết quả dưới đây đo trên **dữ liệu MÔ PHỎNG** (`synthetic=true`). "
        "Cột *Mức hấp dẫn mô phỏng* là trung bình `sigmoid(oracle_scores)` (mức hấp dẫn thật theo bộ mô phỏng), "
        "**không phải CTR thật**.",
        "",
        f"- Commit: `{meta.get('git_commit', 'unknown')[:7]}` | `as_of`: `{metrics['as_of']}` | "
        f"Top-{metrics['k']} | Số user đánh giá: **{metrics['n_users_evaluated']}** "
        f"(trung bình **{metrics['mean_candidates_per_user']:.1f}** ứng viên/user).",
        f"- Trần đa dạng (`lambdamart_diverse`): `max_per_author={metrics['diversity_caps']['max_per_author']}`, "
        f"`max_per_topic={metrics['diversity_caps']['max_per_topic']}`.",
        "",
        "| Hệ thống | Mức hấp dẫn mô phỏng | Tác giả khác nhau | Chủ đề khác nhau | Tỉ lệ bài bạn bè | Tuổi bài TB (giờ) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in SYSTEMS_ORDER:
        m = metrics["systems"][name]
        lines.append(
            f"| `{name}` | {m['mean_simulated_attractiveness']:.4f} | {m['distinct_authors']:.2f} | "
            f"{m['distinct_topics']:.2f} | {m['friend_ratio']:.3f} | {m['mean_post_age_h']:.2f} |"
        )
    diff = metrics["lambdamart_minus_best_baseline"]
    lines.extend([
        "",
        f"- Chênh lệch `lambdamart - {metrics['best_baseline']}` (bootstrap theo user, "
        f"{int(diff['confidence'] * 100)}% CI, n={diff['n_users']}): "
        f"**{diff['mean']:+.4f}** [{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}].",
    ])
    return "\n".join(lines) + "\n"
