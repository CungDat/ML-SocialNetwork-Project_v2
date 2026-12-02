"""Slice 4.5: feature point-in-time và chia theo thời gian, trên dữ liệu MÔ PHỎNG."""
import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.common.config import load_config
from src.newsfeed.features import (
    FEATURES, LABELS, build_features, load_observable, time_split, validate_feature_config,
)
from src.newsfeed.simulate import save, simulate
from scripts import build_newsfeed_features

CFG = load_config("newsfeed")


def small():
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8)
    cfg["features"].update(warmup_days=3, val_days=2, test_days=2)
    return cfg


@pytest.fixture(scope="module")
def data():
    return simulate(small(), seed=7)["observable"]


@pytest.fixture(scope="module")
def table(data):
    return build_features(data, small())


def past_only(table, before):
    return table[table["shown_at"] < before][["impression_id", *FEATURES]].reset_index(drop=True)


# --- hình dạng ------------------------------------------------------------------

def test_one_row_per_impression_with_documented_columns(data, table):
    assert len(table) == len(data["impressions"]) and table["impression_id"].is_monotonic_increasing
    assert list(table.columns) == ["impression_id", "session_id", "user_id", "post_id", "shown_at", "position",
                                   *FEATURES, *LABELS]
    assert np.isfinite(table[list(FEATURES)].to_numpy(dtype=float)).all()


def test_no_latent_name_and_no_logging_artifact_among_features():
    assert not {"interest", "quality", "tie", "position", *LABELS} & set(FEATURES)
    assert len(set(FEATURES)) == len(FEATURES)


# --- không rò rỉ tương lai --------------------------------------------------------

@pytest.mark.parametrize("fraction", [0.35, 0.6, 0.85])
def test_truncating_the_future_does_not_change_the_past(data, table, fraction):
    cut = int(data["impressions"]["shown_at"].quantile(fraction))
    truncated = {**data, "impressions": data["impressions"].query("shown_at < @cut"),
                 "events": data["events"].query("at < @cut")}
    pd.testing.assert_frame_equal(past_only(build_features(truncated, small()), cut), past_only(table, cut))


def test_inventing_future_events_does_not_change_the_past(data, table):
    cut = int(data["impressions"]["shown_at"].median())
    later = data["impressions"].query("shown_at >= @cut")
    fake = pd.DataFrame({"impression_id": later["impression_id"], "user_id": later["user_id"],
                         "post_id": later["post_id"], "type": "like", "at": later["shown_at"] + 1})
    changed = {**data, "events": pd.concat([data["events"], fake], ignore_index=True)}
    after = build_features(changed, small())
    pd.testing.assert_frame_equal(past_only(after, cut), past_only(table, cut))
    assert not after[list(FEATURES)].equals(table[list(FEATURES)]), "sự kiện giả phải có tác dụng về sau"


def test_nothing_happening_at_or_after_the_impression_counts(data, table):
    """Sự kiện đúng thời điểm hiển thị không được tính (chỉ 'trước')."""
    row = table.iloc[len(table) // 2]
    now = pd.DataFrame({"impression_id": [row["impression_id"]], "user_id": [row["user_id"]],
                        "post_id": [row["post_id"]], "type": ["click"], "at": [int(row["shown_at"])]})
    after = build_features({**data, "events": pd.concat([data["events"], now], ignore_index=True)}, small())
    same = after[after["shown_at"] == row["shown_at"]][list(FEATURES)]
    pd.testing.assert_frame_equal(same, table[table["shown_at"] == row["shown_at"]][list(FEATURES)])


def test_features_match_a_brute_force_recount(data, table):
    posts = data["posts"].set_index("post_id")
    imp = data["impressions"].join(posts[["author_id", "topic"]], on="post_id")
    ev = data["events"].join(posts[["author_id", "topic"]], on="post_id")
    friends = {(a, b) for a, b in data["friendships"].itertuples(index=False)}
    friends |= {(b, a) for a, b in friends}
    for r in table.sample(120, random_state=1).itertuples():
        t, u, p = r.shown_at, r.user_id, r.post_id
        author, topic = posts.loc[p, "author_id"], posts.loc[p, "topic"]
        e, i = ev[ev["at"] < t], imp[imp["shown_at"] < t]
        clicks = e[e["type"] == "click"]
        assert r.is_friend == int((u, author) in friends)
        assert r.post_age_h == pytest.approx((t - posts.loc[p, "created_at"]) / 3600)
        assert r.viewer_author_clicks == ((clicks["user_id"] == u) & (clicks["author_id"] == author)).sum()
        assert r.viewer_author_impressions == ((i["user_id"] == u) & (i["author_id"] == author)).sum()
        assert r.post_impressions == (i["post_id"] == p).sum()
        assert r.post_clicks == (clicks["post_id"] == p).sum()
        assert r.post_likes == ((e["type"] == "like") & (e["post_id"] == p)).sum()
        assert r.viewer_clicks == (clicks["user_id"] == u).sum()
        mine = clicks[clicks["user_id"] == u]
        k = small()["sim"]["n_topics"]
        s = small()["features"]["prior_strength"]
        assert r.viewer_topic_share == pytest.approx(((mine["topic"] == topic).sum() + s / k) / (len(mine) + s))
        who = set(clicks[clicks["post_id"] == p]["user_id"])
        assert r.friends_clicked_post == sum((u, v) in friends for v in who)


def test_labels_are_what_happened_after_within_the_window(data, table):
    window = small()["features"]["label_window_s"]
    m = data["events"].merge(data["impressions"][["impression_id", "shown_at"]], on="impression_id")
    m = m[(m["at"] > m["shown_at"]) & (m["at"] <= m["shown_at"] + window)]
    for kind in LABELS:
        expected = table["impression_id"].isin(m[m["type"] == kind]["impression_id"]).astype("int8")
        np.testing.assert_array_equal(table[kind].to_numpy(), expected.to_numpy())


def test_same_input_same_table(data, table):
    shuffled = {k: v.sample(frac=1, random_state=3).reset_index(drop=True) for k, v in data.items()}
    pd.testing.assert_frame_equal(build_features(shuffled, small()), table)


# --- chia theo thời gian ------------------------------------------------------------

def test_time_split_is_ordered_with_embargo_and_whole_sessions(table):
    cfg = small()
    splits, stats = time_split(table, cfg)
    window, day = cfg["features"]["label_window_s"], 86400
    val_start, test_start = 6 * day, 8 * day  # days=10, val 2, test 2
    tr, va, te = splits["train"], splits["val"], splits["test"]
    assert tr["shown_at"].min() >= 3 * day and tr["shown_at"].max() + window <= val_start
    assert va["shown_at"].min() >= val_start and va["shown_at"].max() + window <= test_start
    assert te["shown_at"].min() >= test_start and min(len(tr), len(va), len(te)) > 0
    ids = [set(s["session_id"]) for s in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    assert stats["n_total"] == len(tr) + len(va) + len(te) + stats["n_warmup"] + stats["n_embargo"]
    assert stats["n_embargo"] >= 0 and stats["n_warmup"] > 0


@pytest.mark.parametrize("key,value", [
    ("warmup_days", 8), ("val_days", 0), ("test_days", 0), ("label_window_s", 0),
    ("prior_ctr", 1.5), ("prior_strength", 0), ("warmup_days", -1),
])
def test_invalid_feature_config(key, value):
    cfg = small()
    cfg["features"][key] = value
    with pytest.raises(ValueError):
        validate_feature_config(cfg)


def test_shipped_feature_config_is_valid():
    validate_feature_config(CFG)


# --- đọc/ghi -----------------------------------------------------------------------

def test_loader_never_needs_the_latent_folder(tmp_path):
    cfg = small()
    save(simulate(cfg, 7), tmp_path, cfg, 7)
    shutil.rmtree(tmp_path / "latent")
    observable, manifest = load_observable(tmp_path)
    assert manifest["synthetic"] is True and len(build_features(observable, cfg))


@pytest.mark.parametrize("damage", ["manifest", "table", "not_synthetic"])
def test_loader_rejects_data_that_does_not_match_its_manifest(tmp_path, damage):
    cfg = small()
    save(simulate(cfg, 7), tmp_path, cfg, 7)
    if damage == "manifest":
        (tmp_path / "manifest.json").unlink()
    elif damage == "table":
        pd.read_parquet(tmp_path / "events.parquet").head(5).to_parquet(tmp_path / "events.parquet", index=False)
    else:
        m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        (tmp_path / "manifest.json").write_text(json.dumps({**m, "synthetic": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_observable(tmp_path)


def test_script_writes_splits_next_to_the_data_and_reports_as_synthetic(tmp_path, monkeypatch):
    cfg = small()
    save(simulate(cfg, 7), tmp_path, cfg, 7)
    reports = []
    monkeypatch.setattr(build_newsfeed_features, "write_report",
                        lambda n, m, meta: reports.append((n, m, meta)) or tmp_path)
    monkeypatch.setattr(build_newsfeed_features, "load_cfg", small)
    assert build_newsfeed_features.main(["--data", str(tmp_path)]) == 0
    for name in ("train", "val", "test"):
        assert (tmp_path / "features" / f"{name}.parquet").exists()
    manifest = json.loads((tmp_path / "features" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True and manifest["features"] == list(FEATURES) and manifest["source_sha256"]
    [(name, metrics, meta)] = reports
    assert name == "newsfeed_features_stats" and meta["synthetic"] is True and meta["dataset"] == "newsfeed_sim"
    assert metrics["splits"]["train"]["rows"] > 0


def test_script_without_data_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(build_newsfeed_features, "write_report", lambda *a, **k: pytest.fail("không được ghi"))
    assert build_newsfeed_features.main(["--data", str(tmp_path / "none")]) == 1


def test_history_is_informative_about_clicks_on_simulated_data(table):
    """Chỉ kiểm tra feature được nối đúng chiều; không phải kết quả đánh giá."""
    later = table[table["shown_at"] > table["shown_at"].quantile(0.5)]
    high = later[later["viewer_topic_share"] > later["viewer_topic_share"].quantile(0.8)]["click"].mean()
    low = later[later["viewer_topic_share"] < later["viewer_topic_share"].quantile(0.2)]["click"].mean()
    assert high > low
