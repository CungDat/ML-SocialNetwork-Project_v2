"""Baseline không học. Mỗi hệ thống: (bảng feature, cấu hình, seed) -> điểm, điểm cao xếp trước.

Không hệ thống nào đọc nhãn, vị trí hiển thị hay biến ẩn.
"""
from __future__ import annotations

import numbers

import numpy as np
import pandas as pd

# Các số hạng heuristic được phép dùng; trọng số đặt trong configs/newsfeed.yaml trước khi xem kết quả.
TERMS = {
    "freshness": lambda t, h: 0.5 ** (t["post_age_h"].to_numpy(float) / h["freshness_halflife_h"]),
    "log_post_clicks": lambda t, h: np.log1p(t["post_clicks"].to_numpy(float)),
    "is_friend": lambda t, h: t["is_friend"].to_numpy(float),
    "viewer_topic_share": lambda t, h: t["viewer_topic_share"].to_numpy(float),
    "viewer_author_ctr": lambda t, h: t["viewer_author_ctr"].to_numpy(float),
}


def validate_heuristic(cfg: dict) -> None:
    h = cfg["heuristic"]
    weights = h["weights"]
    unknown = set(weights) - set(TERMS)
    if not weights or unknown:
        raise ValueError(f"heuristic.weights cần ít nhất một số hạng trong {sorted(TERMS)}; lạ: {sorted(unknown)}")
    if not all(isinstance(w, numbers.Real) and np.isfinite(w) for w in weights.values()):
        raise ValueError("heuristic.weights phải là số hữu hạn")
    if not h["freshness_halflife_h"] > 0:
        raise ValueError("heuristic.freshness_halflife_h phải > 0")


def _random(table: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 1]).random(len(table))


def _newest(table, cfg, seed):
    return -table["post_age_h"].to_numpy(float)


def _popular(table, cfg, seed):
    return table["post_clicks"].to_numpy(float)


def _friends_first(table, cfg, seed):
    age = table["post_age_h"].to_numpy(float)
    return table["is_friend"].to_numpy(float) * (age.max(initial=0.0) + 1.0) - age


def _heuristic(table, cfg, seed):
    validate_heuristic(cfg)
    h = cfg["heuristic"]
    return sum(w * TERMS[name](table, h) for name, w in h["weights"].items())


SYSTEMS = {"random": _random, "newest": _newest, "popular": _popular, "friends_first": _friends_first,
           "heuristic": _heuristic}
