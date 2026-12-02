"""TRẦN THAM CHIẾU: xếp theo xác suất thật của bộ sinh, tính từ biến ẨN. Không phải một hệ thống.

Chỉ để đọc khoảng cách còn lại tới mức tối đa trên dữ liệu MÔ PHỎNG. Đây là mã duy nhất được đọc latent/;
chỉ scripts/eval_newsfeed.py được import (có test). Không gồm nhiễu và thiên lệch vị trí.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.newsfeed.simulate import LATENT_TABLES, _table_hash


def load_latent(data_dir: Path, manifest: dict) -> dict:
    tables = {name: pd.read_parquet(Path(data_dir) / "latent" / f"{name}.parquet")[cols]
              for name, cols in LATENT_TABLES.items()}
    wrong = [name for name, df in tables.items() if _table_hash(df) != manifest["sha256"].get(name)]
    if wrong:
        raise ValueError(f"bảng biến ẩn không khớp manifest: {wrong}")
    return tables


def oracle_scores(table: pd.DataFrame, observable: dict, latent: dict, cfg: dict) -> np.ndarray:
    b = cfg["behaviour"]
    posts = observable["posts"].set_index("post_id")
    p = table["post_id"].to_numpy()
    u = table["user_id"].to_numpy()
    author = posts.loc[p, "author_id"].to_numpy()
    interest = latent["user_interest"].set_index(["user_id", "topic"])["interest"]
    interest = interest.loc[list(zip(u, posts.loc[p, "topic"].to_numpy()))].to_numpy()
    quality = latent["post_quality"].set_index("post_id")["quality"].loc[p].to_numpy()
    ties = {(a, c): t for a, c, t in latent["tie_strength"].itertuples(index=False)}
    friends = {(a, c) for a, c in observable["friendships"][["user_a", "user_b"]].itertuples(index=False)}
    pairs = [(min(a, c), max(a, c)) for a, c in zip(u, author)]
    strength = np.array([ties.get(pair, 0.0) for pair in pairs])
    is_friend = np.array([pair in friends for pair in pairs], dtype=float)
    age_h = (table["shown_at"].to_numpy() - posts.loc[p, "created_at"].to_numpy()) / 3600
    return (b["bias"] + b["w_interest"] * interest + b["w_quality"] * quality + b["w_tie"] * strength
            + b["w_friend"] * is_friend + b["w_fresh"] * 0.5 ** (age_h / b["fresh_halflife_h"]))
