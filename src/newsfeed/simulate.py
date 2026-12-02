"""Sinh dữ liệu newsfeed MÔ PHỎNG: người dùng, bạn bè, bài đăng, lượt hiển thị, click/like/comment.

Chống vòng tròn (REVIEW F-27): hành vi sinh từ biến ẨN (sở thích thật, chất lượng bài, độ thân) được lưu
riêng; bảng quan sát không chứa chúng. Chính sách hiển thị không biết biến ẩn. Ba luồng ngẫu nhiên tách rời
(thế giới, hiển thị, hành vi) nên đổi tham số hành vi không làm đổi những gì đã được hiển thị.
Thời gian là số giây (int) kể từ mốc 0 của mô phỏng. Công thức: docs/data_cards/newsfeed_sim.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = {
    "users": ["user_id"],
    "friendships": ["user_a", "user_b"],
    "posts": ["post_id", "author_id", "topic", "created_at"],
    "impressions": ["impression_id", "session_id", "user_id", "post_id", "shown_at", "position"],
    "events": ["impression_id", "user_id", "post_id", "type", "at"],
}
LATENT_TABLES = {
    "user_interest": ["user_id", "topic", "interest"],
    "post_quality": ["post_id", "quality"],
    "tie_strength": ["user_a", "user_b", "tie"],
}
EVENT_TYPES = ("click", "like", "comment")


def validate_config(cfg: dict) -> None:
    s, b = cfg["sim"], cfg["behaviour"]
    checks = {
        "n_users >= 2": s["n_users"] >= 2, "n_topics >= 2": s["n_topics"] >= 2, "n_posts >= 1": s["n_posts"] >= 1,
        "feed_size >= 1": s["feed_size"] >= 1, "0 <= friend_share <= 1": 0 <= s["friend_share"] <= 1,
        "max_post_age_h > 0": s["max_post_age_h"] > 0, "days*24 > max_post_age_h": s["days"] * 24 > s["max_post_age_h"],
        "mean_friends >= 0": s["mean_friends"] >= 0, "sessions_per_day > 0": s["sessions_per_day"] > 0,
        "interest_concentration > 0": s["interest_concentration"] > 0,
        "position_decay >= 0": b["position_decay"] >= 0, "noise_sd >= 0": b["noise_sd"] >= 0,
        "fresh_halflife_h > 0": b["fresh_halflife_h"] > 0,
        "delays > 0": b["mean_click_delay_s"] > 0 and b["mean_react_delay_s"] > 0,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"newsfeed config sai: {failed}")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _world(s: dict, rng: np.random.Generator) -> dict:
    n, k = s["n_users"], s["n_topics"]
    theta = rng.dirichlet(np.full(k, s["interest_concentration"]), size=n)
    interest = theta / theta.max(axis=1, keepdims=True)  # 0..1, chủ đề thích nhất = 1
    unit = theta / np.linalg.norm(theta, axis=1, keepdims=True)
    weight = np.exp(s["homophily"] * (unit @ unit.T))
    np.fill_diagonal(weight, 0.0)
    pairs: set[tuple[int, int]] = set()
    for u in range(n):
        m = min(int(rng.poisson(s["mean_friends"] / 2)), n - 1)
        for v in rng.choice(n, size=m, replace=False, p=weight[u] / weight[u].sum()):
            pairs.add((min(u, int(v)), max(u, int(v))))
    pairs_sorted = sorted(pairs)
    tie = rng.uniform(0, 1, size=len(pairs_sorted))

    activity = rng.lognormal(mean=-0.5, sigma=1.0, size=n)  # trung bình e^0 = 1
    horizon = s["days"] * 86400
    created = np.sort(rng.integers(0, horizon, size=s["n_posts"]))
    author = rng.choice(n, size=s["n_posts"], p=activity / activity.sum())
    cumulative = theta[author].cumsum(axis=1)
    topic = np.minimum((rng.uniform(size=(s["n_posts"], 1)) > cumulative).sum(axis=1), k - 1)
    quality = rng.normal(0, 1, size=s["n_posts"])
    return {"interest": interest, "pairs": pairs_sorted, "tie": tie, "activity": activity,
            "created": created, "author": author, "topic": topic, "quality": quality}


def _exposures(s: dict, w: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Chính sách ghi log: bài còn mới, chưa xem, không phải của mình; ưu tiên một phần bài của bạn;
    thứ tự ngẫu nhiên. Không dùng biến ẩn nào."""
    n, horizon, window = s["n_users"], s["days"] * 86400, int(s["max_post_age_h"] * 3600)
    friends: list[set[int]] = [set() for _ in range(n)]
    for a, b in w["pairs"]:
        friends[a].add(b)
        friends[b].add(a)
    friend_arrays = [np.array(sorted(f), dtype=int) for f in friends]

    rates = s["sessions_per_day"] * w["activity"] * (horizon - window) / 86400
    counts = rng.poisson(rates)
    users = np.repeat(np.arange(n), counts)
    times = rng.integers(window, horizon, size=len(users))
    order = np.lexsort((users, times))
    seen: list[set[int]] = [set() for _ in range(n)]
    rows: list[tuple] = []
    session = 0
    for u, t in zip(users[order], times[order]):
        u, t = int(u), int(t)
        lo, hi = np.searchsorted(w["created"], [t - window, t], side="left")
        pool = np.arange(lo, hi)
        pool = pool[w["author"][pool] != u]
        if seen[u]:
            pool = pool[~np.isin(pool, np.fromiter(seen[u], dtype=int))]
        if not len(pool):
            continue
        from_friends = pool[np.isin(w["author"][pool], friend_arrays[u])]
        n_friend = min(int(round(s["feed_size"] * s["friend_share"])), len(from_friends))
        first = rng.choice(from_friends, size=n_friend, replace=False) if n_friend else np.empty(0, dtype=int)
        rest_pool = np.setdiff1d(pool, first, assume_unique=True)
        n_rest = min(s["feed_size"] - n_friend, len(rest_pool))
        feed = rng.permutation(np.concatenate([first, rng.choice(rest_pool, size=n_rest, replace=False)]))
        for position, post in enumerate(feed):
            rows.append((len(rows), session, u, int(post), t, position))
            seen[u].add(int(post))
        session += 1
    return pd.DataFrame(rows, columns=SCHEMA["impressions"]).astype("int64")


def _behaviour(b: dict, w: dict, imp: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    tie = {pair: t for pair, t in zip(w["pairs"], w["tie"])}
    u, p = imp["user_id"].to_numpy(), imp["post_id"].to_numpy()
    author, shown = w["author"][p], imp["shown_at"].to_numpy()
    strength = np.array([tie.get((min(a, c), max(a, c)), -1.0) for a, c in zip(u, author)])
    is_friend = (strength >= 0).astype(float)
    strength = np.clip(strength, 0, None)
    interest = w["interest"][u, w["topic"][p]]
    quality = w["quality"][p]
    fresh = 0.5 ** ((shown - w["created"][p]) / 3600 / b["fresh_halflife_h"])
    size = len(imp)
    logit = (b["bias"] + b["w_interest"] * interest + b["w_quality"] * quality + b["w_tie"] * strength
             + b["w_friend"] * is_friend + b["w_fresh"] * fresh + rng.normal(0, 1, size) * b["noise_sd"])
    examine = (imp["position"].to_numpy() + 1.0) ** -b["position_decay"]
    clicked = rng.uniform(size=size) < examine * _sigmoid(logit)
    liked = clicked & (rng.uniform(size=size) < _sigmoid(
        b["like_bias"] + b["w_like_quality"] * quality + b["w_like_interest"] * interest))
    commented = clicked & (rng.uniform(size=size) < _sigmoid(
        b["comment_bias"] + b["w_comment_tie"] * strength + b["w_comment_interest"] * interest))

    click_at = shown + 1 + rng.exponential(b["mean_click_delay_s"], size).astype("int64")
    frames = []
    for kind, mask in zip(EVENT_TYPES, (clicked, liked, commented)):
        at = click_at if kind == "click" else click_at + 1 + rng.exponential(b["mean_react_delay_s"], size).astype("int64")
        frames.append(pd.DataFrame({"impression_id": imp["impression_id"].to_numpy()[mask], "user_id": u[mask],
                                    "post_id": p[mask], "type": kind, "at": at[mask]}))
    events = pd.concat(frames, ignore_index=True)
    return events.sort_values(["at", "impression_id", "type"], kind="mergesort").reset_index(drop=True)


def simulate(cfg: dict, seed: int) -> dict:
    """Trả {"observable": {tên: bảng}, "latent": {tên: bảng}}."""
    validate_config(cfg)
    s = cfg["sim"]
    world_rng, exposure_rng, behaviour_rng = (np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(3))
    w = _world(s, world_rng)
    impressions = _exposures(s, w, exposure_rng)
    events = _behaviour(cfg["behaviour"], w, impressions, behaviour_rng)
    n, k = s["n_users"], s["n_topics"]
    pairs = np.array(w["pairs"], dtype="int64").reshape(-1, 2)
    post_ids = np.arange(s["n_posts"], dtype="int64")
    observable = {
        "users": pd.DataFrame({"user_id": np.arange(n, dtype="int64")}),
        "friendships": pd.DataFrame(pairs, columns=SCHEMA["friendships"]),
        "posts": pd.DataFrame({"post_id": post_ids, "author_id": w["author"].astype("int64"),
                               "topic": w["topic"].astype("int64"), "created_at": w["created"].astype("int64")}),
        "impressions": impressions,
        "events": events,
    }
    latent = {
        "user_interest": pd.DataFrame({"user_id": np.repeat(np.arange(n, dtype="int64"), k),
                                       "topic": np.tile(np.arange(k, dtype="int64"), n),
                                       "interest": w["interest"].ravel()}),
        "post_quality": pd.DataFrame({"post_id": post_ids, "quality": w["quality"]}),
        "tie_strength": pd.DataFrame({"user_a": pairs[:, 0], "user_b": pairs[:, 1], "tie": w["tie"]}),
    }
    return {"observable": observable, "latent": latent}


def _table_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()


def save(world: dict, out_dir: Path, cfg: dict, seed: int) -> dict:
    """Bảng quan sát ở out_dir, biến ẩn ở out_dir/latent (feature KHÔNG được đọc thư mục này)."""
    out_dir = Path(out_dir)
    manifest = {"synthetic": True, "dataset": "newsfeed_sim", "seed": seed, "config": cfg, "rows": {}, "sha256": {}}
    for group, folder in (("observable", out_dir), ("latent", out_dir / "latent")):
        folder.mkdir(parents=True, exist_ok=True)
        for name, df in world[group].items():
            df.to_parquet(folder / f"{name}.parquet", index=False)
            manifest["rows"][name] = int(len(df))
            manifest["sha256"][name] = _table_hash(df)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
