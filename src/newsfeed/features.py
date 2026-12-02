"""Feature point-in-time và chia theo thời gian cho newsfeed (Slice 4.5), trên dữ liệu MÔ PHỎNG.

Quy tắc: feature của một lượt hiển thị tại thời điểm t chỉ dùng sự kiện có at < t và lượt hiển thị có
shown_at < t. Nhãn là phản ứng trong (t, t + label_window_s]. Chỉ đọc bảng quan sát, không bao giờ đọc latent/.
Đồ thị bạn bè không có mốc thời gian nên coi như cố định. `position` là dấu vết của chính sách ghi log, được
giữ trong bảng để phân tích nhưng KHÔNG phải feature.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.newsfeed.simulate import SCHEMA, _table_hash

LABELS = ("click", "like", "comment")
FEATURES = (
    "is_friend", "common_friends", "post_age_h",
    "viewer_impressions", "viewer_clicks", "viewer_ctr", "viewer_topic_share", "viewer_topic_ctr",
    "viewer_author_impressions", "viewer_author_clicks", "viewer_author_likes", "viewer_author_comments",
    "viewer_author_ctr",
    "post_impressions", "post_clicks", "post_likes", "post_comments", "post_ctr", "friends_clicked_post",
    "author_impressions", "author_ctr",
)


def validate_feature_config(cfg: dict) -> None:
    f, days = cfg["features"], cfg["sim"]["days"]
    checks = {
        "label_window_s > 0": f["label_window_s"] > 0, "warmup_days >= 0": f["warmup_days"] >= 0,
        "val_days > 0": f["val_days"] > 0, "test_days > 0": f["test_days"] > 0,
        "warmup + val + test < days": f["warmup_days"] + f["val_days"] + f["test_days"] < days,
        "0 < prior_ctr < 1": 0 < f["prior_ctr"] < 1, "prior_strength > 0": f["prior_strength"] > 0,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"newsfeed features config sai: {failed}")


def load_observable(data_dir: Path) -> tuple[dict, dict]:
    """Đọc đúng các bảng quan sát và đối chiếu hash với manifest."""
    data_dir = Path(data_dir)
    try:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        tables = {name: pd.read_parquet(data_dir / f"{name}.parquet")[cols] for name, cols in SCHEMA.items()}
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(f"không đọc được dữ liệu mô phỏng ở {data_dir}: {type(e).__name__}") from e
    if manifest.get("synthetic") is not True:
        raise ValueError("manifest phải ghi synthetic=true")
    wrong = [name for name, df in tables.items() if _table_hash(df) != manifest["sha256"].get(name)]
    if wrong:
        raise ValueError(f"bảng không khớp manifest: {wrong}")
    return tables, manifest


def build_features(data: dict, cfg: dict) -> pd.DataFrame:
    f = cfg["features"]
    n_topics = cfg["sim"]["n_topics"]
    prior, strength, window = f["prior_ctr"], f["prior_strength"], f["label_window_s"]

    posts = data["posts"].set_index("post_id")
    author_of, topic_of, created_of = (posts[c].to_dict() for c in ("author_id", "topic", "created_at"))
    friends: dict[int, set] = defaultdict(set)
    for a, b in data["friendships"][["user_a", "user_b"]].itertuples(index=False):
        friends[a].add(b)
        friends[b].add(a)

    imp = data["impressions"].sort_values(["shown_at", "impression_id"], kind="mergesort")
    ev = data["events"].sort_values(["at", "impression_id", "type"], kind="mergesort")
    shown_rows = list(imp[["impression_id", "session_id", "user_id", "post_id", "shown_at", "position"]]
                      .itertuples(index=False, name=None))
    event_rows = list(ev[["at", "type", "user_id", "post_id"]].itertuples(index=False, name=None))

    # Bộ đếm lịch sử; khóa là người xem, (người xem, chủ đề), (người xem, tác giả), bài, tác giả.
    count: dict[str, defaultdict] = defaultdict(lambda: defaultdict(int))
    clickers: dict[int, set] = defaultdict(set)

    def add(kind: str, user: int, post: int) -> None:
        author, topic = author_of[post], topic_of[post]
        for name, key in (("viewer", user), ("viewer_topic", (user, topic)), ("viewer_author", (user, author)),
                          ("post", post), ("author", author)):
            count[f"{name}_{kind}"][key] += 1

    def ctr(name: str, key) -> float:
        return (count[f"{name}_click"][key] + prior * strength) / (count[f"{name}_impression"][key] + strength)

    rows, i_seen, e_seen, current = [], 0, 0, None
    for impression_id, session_id, u, p, t, position in shown_rows:
        if t != current:  # nạp mọi thứ xảy ra TRƯỚC t
            current = t
            while i_seen < len(shown_rows) and shown_rows[i_seen][4] < t:
                add("impression", shown_rows[i_seen][2], shown_rows[i_seen][3])
                i_seen += 1
            while e_seen < len(event_rows) and event_rows[e_seen][0] < t:
                _, kind, user, post = event_rows[e_seen]
                add(kind, user, post)
                if kind == "click":
                    clickers[post].add(user)
                e_seen += 1
        author, topic = author_of[p], topic_of[p]
        va, vt = (u, author), (u, topic)
        rows.append((
            impression_id, session_id, u, p, t, position,
            int(author in friends[u]), len(friends[u] & friends[author]), (t - created_of[p]) / 3600,
            count["viewer_impression"][u], count["viewer_click"][u], ctr("viewer", u),
            (count["viewer_topic_click"][vt] + strength / n_topics) / (count["viewer_click"][u] + strength),
            ctr("viewer_topic", vt),
            count["viewer_author_impression"][va], count["viewer_author_click"][va],
            count["viewer_author_like"][va], count["viewer_author_comment"][va], ctr("viewer_author", va),
            count["post_impression"][p], count["post_click"][p], count["post_like"][p], count["post_comment"][p],
            ctr("post", p), len(friends[u] & clickers[p]),
            count["author_impression"][author], ctr("author", author),
        ))
    columns = ["impression_id", "session_id", "user_id", "post_id", "shown_at", "position", *FEATURES]
    table = pd.DataFrame(rows, columns=columns).sort_values("impression_id", kind="mergesort").reset_index(drop=True)

    delay = data["events"].merge(data["impressions"][["impression_id", "shown_at"]], on="impression_id")
    delay = delay[(delay["at"] > delay["shown_at"]) & (delay["at"] <= delay["shown_at"] + window)]
    for kind in LABELS:
        table[kind] = table["impression_id"].isin(delay[delay["type"] == kind]["impression_id"]).astype("int8")
    return table


def time_split(table: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    """train < val < test theo thời gian. Bỏ phần khởi động và vùng đệm dài bằng cửa sổ nhãn trước mỗi mốc,
    để nhãn của tập trước không nhìn sang tập sau. Cả phiên cùng shown_at nên không bị cắt đôi."""
    validate_feature_config(cfg)
    f, day = cfg["features"], 86400
    end = cfg["sim"]["days"] * day
    test_start = end - f["test_days"] * day
    val_start = test_start - f["val_days"] * day
    warm, window, t = f["warmup_days"] * day, f["label_window_s"], table["shown_at"]
    masks = {
        "train": (t >= warm) & (t + window <= val_start),
        "val": (t >= val_start) & (t + window <= test_start),
        "test": t >= test_start,
    }
    splits = {name: table[m].reset_index(drop=True) for name, m in masks.items()}
    stats = {"n_total": len(table), "n_warmup": int((t < warm).sum())}
    stats["n_embargo"] = stats["n_total"] - stats["n_warmup"] - sum(len(s) for s in splits.values())
    stats["boundaries_s"] = {"train_from": warm, "val_from": val_start, "test_from": test_start}
    stats["splits"] = {
        name: {"rows": len(s), "sessions": int(s["session_id"].nunique()),
               **{f"{k}_rate": float(np.mean(s[k])) if len(s) else None for k in LABELS}}
        for name, s in splits.items()
    }
    return splits, stats
