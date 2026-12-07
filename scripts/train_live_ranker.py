"""Huấn luyện mô hình LambdaMART ứng viên từ log SQLite chế độ live (G4).

Chạy: python scripts/train_live_ranker.py [--db var/newsfeed_live.sqlite] [--registry var/newsfeed_registry]
Từ chối (mã 2) khi dữ liệu ít hơn ngưỡng trong configs/recommendation.yaml: live.train.
KHÔNG tự kích hoạt mô hình và KHÔNG ghi vào results/. Dùng python tasks.py promote-feed <id> --yes để đổi.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.recommendation.live_store import LiveFeedStore  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.newsfeed import live_registry  # noqa: E402
from src.newsfeed.features import FEATURES, LABELS, FeatureState  # noqa: E402
from src.newsfeed.metrics import ranking_metrics  # noqa: E402
from src.newsfeed.ranker import train_ranker  # noqa: E402


def build_live_feature_table(store: LiveFeedStore, nf_cfg: dict, label_window_s: int) -> pd.DataFrame:
    """Dựng bảng feature point-in-time từ SQLite bằng đúng lớp FeatureState như offline."""
    snap = store.load_all_for_replay()
    state = FeatureState(None, None, nf_cfg)
    for a, b in snap["friendships"]:
        state.add_friendship(a, b)
    for p in snap["posts"]:
        state.add_post(p["post_id"], p["author_id"], p["topic"], p["created_at"])

    imps = snap["impressions"]  # đã sắp theo (shown_at, event_id)
    evs = snap["events"]        # đã sắp theo (at, event_id)

    # Tra cứu phản ứng trong (shown_at, shown_at + label_window_s]
    ev_by_pair: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for e in evs:
        ev_by_pair[(e["user_id"], e["post_id"])].append((int(e["at"]), e["type"]))

    session_map: dict[tuple, int] = {}
    rows = []
    i_seen = 0
    e_seen = 0
    current_t: int | None = None

    for idx, imp in enumerate(imps):
        t = int(imp["shown_at"])
        u, p = imp["user_id"], imp["post_id"]
        if p not in state.author_of:
            continue
        if t != current_t:
            current_t = t
            while i_seen < len(imps) and int(imps[i_seen]["shown_at"]) < t:
                prev = imps[i_seen]
                if prev["post_id"] in state.author_of:
                    state.add_impression(prev["user_id"], prev["post_id"])
                i_seen += 1
            while e_seen < len(evs) and int(evs[e_seen]["at"]) < t:
                prev_e = evs[e_seen]
                if prev_e["post_id"] in state.author_of:
                    state.add_event(prev_e["type"], prev_e["user_id"], prev_e["post_id"])
                e_seen += 1
        s_key = ("req", imp["request_id"]) if imp.get("request_id") else ("fallback", u, t)
        if s_key not in session_map:
            session_map[s_key] = len(session_map)
        sid = session_map[s_key]
        pos = int(imp["position"]) if imp.get("position") is not None else 0
        hits = {kind: 0 for kind in LABELS}
        for ev_at, kind in ev_by_pair.get((u, p), ()):
            if t < ev_at <= t + label_window_s and kind in hits:
                hits[kind] = 1
        rows.append((idx, sid, u, p, t, pos, *state.row(u, p, t), *(hits[k] for k in LABELS)))

    cols = ["impression_id", "session_id", "user_id", "post_id", "shown_at", "position", *FEATURES, *LABELS]
    return pd.DataFrame(rows, columns=cols)


def split_live_by_time(table: pd.DataFrame, val_fraction: float, label_window_s: int) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Chia train < val theo thời gian phiên, chừa vùng đệm label_window_s giữa train và val."""
    sess_time = table.groupby("session_id")["shown_at"].min().sort_values()
    n_sess = len(sess_time)
    if n_sess < 2:
        raise ValueError("cần ít nhất 2 phiên để chia train/val")
    n_val = max(1, int(round(n_sess * val_fraction)))
    val_start = int(sess_time.iloc[n_sess - n_val])
    train_df = table[table["shown_at"] + label_window_s <= val_start].reset_index(drop=True)
    val_df = table[table["shown_at"] >= val_start].reset_index(drop=True)
    return train_df, val_df, val_start


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    rec_cfg = load_config("recommendation")
    nf_cfg = load_config("newsfeed")
    seed = int(load_config("base")["seed"])
    live_cfg = rec_cfg["live"]
    t_cfg = live_cfg["train"]

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(ROOT / live_cfg["db_path"]))
    p.add_argument("--registry", default=str(ROOT / live_cfg["registry_dir"]))
    p.add_argument("--bundle-id", default=None)
    a = p.parse_args(argv)

    store = LiveFeedStore(Path(a.db))
    label_window_s = int(t_cfg["label_window_s"])
    table = build_live_feature_table(store, nf_cfg, label_window_s)

    n_sessions = int(table["session_id"].nunique()) if len(table) else 0
    n_clicks = int(table["click"].sum()) if len(table) else 0
    n_users = int(table["user_id"].nunique()) if len(table) else 0

    if (n_sessions < int(t_cfg["min_sessions"])
            or n_clicks < int(t_cfg["min_clicks"])
            or n_users < int(t_cfg["min_users"])):
        print(
            f"Từ chối train: dữ liệu live chưa đủ ngưỡng "
            f"(sessions={n_sessions}/{t_cfg['min_sessions']}, "
            f"clicks={n_clicks}/{t_cfg['min_clicks']}, "
            f"users={n_users}/{t_cfg['min_users']}).",
            file=sys.stderr,
        )
        return 2

    train_df, val_df, val_start = split_live_by_time(table, float(t_cfg["val_fraction"]), label_window_s)
    if not len(train_df) or not len(val_df) or int(train_df["click"].sum()) == 0 or int(val_df["click"].sum()) == 0:
        print("Từ chối train: sau khi chia theo thời gian kèm vùng đệm, train hoặc val không có click.", file=sys.stderr)
        return 2

    train_cfg = copy.deepcopy(nf_cfg)
    max_leaf = max(2, len(train_df) // 4)
    train_cfg["ranker"]["grid"]["min_data_in_leaf"] = sorted(
        {max(2, min(int(v), max_leaf)) for v in nf_cfg["ranker"]["grid"]["min_data_in_leaf"]}
    )

    ranker = train_ranker(train_df, val_df, train_cfg, seed=seed)
    val_scores = ranker.predict(val_df)
    val_m, _ = ranking_metrics(val_df, val_scores, nf_cfg["metrics"]["ndcg_k"],
                               tuple(nf_cfg["metrics"]["recall_ks"]), seed=seed)

    bundle_id = a.bundle_id or time.strftime("live-%Y%m%d-%H%M%S")
    metrics = {
        "n_rows": int(len(table)),
        "n_sessions": n_sessions,
        "n_clicks": n_clicks,
        "n_users": n_users,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_start": int(val_start),
        "val": val_m,
        "params": ranker.params,
        "rounds": ranker.rounds,
    }
    folder = live_registry.save_candidate(
        Path(a.registry), bundle_id, ranker.model.model_to_string(), metrics,
        meta={"seed": seed, "label_window_s": label_window_s, "db_path": str(a.db)},
    )
    print(f"Đã lưu ứng viên live: {bundle_id} tại {folder}")
    print(f"Chỉ số val: NDCG@{nf_cfg['metrics']['ndcg_k']}={val_m[f'ndcg@{nf_cfg['metrics']['ndcg_k']}']:.4f}, MRR={val_m['mrr']:.4f}")
    print(f"Chưa kích hoạt. Chạy: python tasks.py promote-feed {bundle_id} --yes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
