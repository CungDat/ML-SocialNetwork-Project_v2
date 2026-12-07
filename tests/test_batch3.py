"""Tests for Batch 3: /rank explainability, diversity caps, serving eval, demo UI, newsfeed docs."""
from __future__ import annotations

import copy

import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from services.recommendation.app import create_app
from services.recommendation.factory import _Model
from services.recommendation.service import InvalidRequest, RecommendationService
from src.common.config import load_config
from src.newsfeed.features import FEATURES, build_features, time_split
from src.newsfeed.simulate import simulate


def _tiny_world(seed: int = 11):
    cfg = copy.deepcopy(load_config("newsfeed"))
    cfg["sim"].update(n_users=25, n_posts=140, days=12, sessions_per_day=1.2, feed_size=6, mean_friends=4)
    cfg["features"].update(warmup_days=2, val_days=2, test_days=2)
    sim = simulate(cfg, seed=seed)
    return cfg, sim["observable"], sim["latent"]


def _train_tiny_booster(cfg: dict, observable: dict) -> _Model:
    table = build_features(observable, cfg)
    splits, _ = time_split(table, cfg)
    train = splits["train"].sort_values("session_id", kind="mergesort")
    groups = train.groupby("session_id", sort=False).size().to_numpy()
    ds = lgb.Dataset(train[list(FEATURES)], label=train["click"].to_numpy(), group=groups)
    booster = lgb.train(
        {"objective": "lambdarank", "num_leaves": 7, "learning_rate": 0.1,
         "min_data_in_leaf": 5, "verbosity": -1, "seed": 42, "num_threads": 1},
        ds, num_boost_round=12,
    )
    return _Model(booster)


# --- Item 1: /rank explainability ----------------------------------------------

def test_rank_explain_returns_top3_group_reasons_and_observable_facts():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    uid = int(obs["users"]["user_id"].iloc[0])

    plain = svc.rank(uid, limit=5)
    assert all("reasons" not in it and "facts" not in it for it in plain["items"])

    explained = svc.rank(uid, limit=5, explain=True)
    assert explained["degraded"] is False
    assert explained["cached"] is False
    assert len(explained["items"]) > 0

    groups_cfg = cfg["robustness"]["ablation_groups"]
    feat_idx = {f: i for i, f in enumerate(FEATURES)}
    post_ids = [it["post_id"] for it in explained["items"]]
    contrib = model.predict_contrib(svc.features(uid, post_ids, svc.as_of))
    assert contrib.shape == (len(post_ids), len(FEATURES) + 1)  # last column is bias

    for row_i, item in enumerate(explained["items"]):
        assert "reasons" in item and "facts" in item
        reasons = item["reasons"]
        assert 1 <= len(reasons) <= 3
        expected = []
        for g, cols in groups_cfg.items():
            total = float(sum(contrib[row_i, feat_idx[c]] for c in cols))
            expected.append((g, total))
        expected.sort(key=lambda x: (-abs(x[1]), x[0]))
        assert [r["group"] for r in reasons] == [g for g, _ in expected[:3]]
        for r, (_, val) in zip(reasons, expected[:3]):
            assert r["contribution"] == pytest.approx(val, abs=1e-6)

        facts = item["facts"]
        pid = item["post_id"]
        assert set(facts) == {"is_friend", "post_age_h", "topic", "author_id", "post_clicks"}
        assert isinstance(facts["is_friend"], bool)
        assert facts["topic"] == int(svc.state.topic_of[pid])
        assert facts["author_id"] == int(svc.state.author_of[pid])
        assert facts["post_age_h"] == pytest.approx((svc.as_of - svc.state.created_of[pid]) / 3600, abs=1e-3)
        assert isinstance(facts["post_clicks"], int) and facts["post_clicks"] >= 0


def test_rank_explain_degraded_has_empty_reasons_and_keeps_facts():
    cfg, obs, _ = _tiny_world()
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model=None)
    uid = int(obs["users"]["user_id"].iloc[0])

    out = svc.rank(uid, limit=4, explain=True)
    assert out["degraded"] is True
    assert len(out["items"]) > 0
    for item in out["items"]:
        assert item["reasons"] == []
        assert set(item["facts"]) == {"is_friend", "post_age_h", "topic", "author_id", "post_clicks"}


def test_rank_cache_separates_explain_true_and_false():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    uid = int(obs["users"]["user_id"].iloc[0])

    r1 = svc.rank(uid, limit=3, explain=False)
    assert r1["cached"] is False and "reasons" not in r1["items"][0]

    r2 = svc.rank(uid, limit=3, explain=True)
    assert r2["cached"] is False and "reasons" in r2["items"][0]

    r3 = svc.rank(uid, limit=3, explain=True)
    assert r3["cached"] is True and "reasons" in r3["items"][0]

    r4 = svc.rank(uid, limit=3, explain=False)
    assert r4["cached"] is True and "reasons" not in r4["items"][0]


def test_http_rank_accepts_explain_and_rejects_non_bool():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    client = TestClient(create_app(svc))
    uid = int(obs["users"]["user_id"].iloc[0])

    resp = client.post("/rank", json={"user_id": uid, "limit": 3, "explain": True})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) > 0
    assert "reasons" in body["items"][0] and "facts" in body["items"][0]

    bad = client.post("/rank", json={"user_id": uid, "limit": 3, "explain": "yes"})
    assert bad.status_code == 422

    with pytest.raises(InvalidRequest):
        svc.rank(uid, limit=3, explain=1)  # type: ignore[arg-type]


# --- Item 2: Diversity caps (max_per_author, max_per_topic) --------------------

def test_diversity_config_defaults_to_off():
    cfg = load_config("recommendation")
    assert cfg["diversity"] == {"max_per_author": None, "max_per_topic": None}


def test_diversity_caps_defer_backfill_keep_scores_and_respect_moderation():
    cfg, obs, _ = _tiny_world(seed=17)
    posts = obs["posts"].copy()
    # Pick 6 posts with timestamps < as_of and control their authors/topics via synthetic service state
    uid = int(obs["users"]["user_id"].iloc[0])
    last = int(max(obs["impressions"]["shown_at"].max(), obs["events"]["at"].max()))
    eligible = posts[(posts["created_at"] < last + 1) & (posts["author_id"] != uid)].head(6).copy()
    pids = [int(p) for p in eligible["post_id"].tolist()]
    # Override author & topic for deterministic cap testing:
    # p0, p1, p2: author=100, topic=1
    # p3: author=101, topic=1
    # p4: author=102, topic=2
    # p5: author=103, topic=3 (will be REMOVED by moderation)
    mapping = {
        pids[0]: (100, 1), pids[1]: (100, 1), pids[2]: (100, 1),
        pids[3]: (101, 1), pids[4]: (102, 2), pids[5]: (103, 3),
    }
    score_map = {pids[0]: 10.0, pids[1]: 9.0, pids[2]: 8.0, pids[3]: 7.0, pids[4]: 6.0, pids[5]: 5.0}

    class _FixedModel:
        def predict(self, table):
            # Service passes kept post_ids in order; look up via captured ids
            return np.array([score_map[p] for p in self._last_ids], dtype=float)

    model = _FixedModel()
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    for pid, (auth, top) in mapping.items():
        svc.state.author_of[pid] = auth
        svc.state.topic_of[pid] = top

    orig_features = svc.features

    def _capture_features(u, ids, now):
        model._last_ids = list(ids)
        return orig_features(u, ids, now)

    svc.features = _capture_features  # type: ignore[method-assign]

    cands = [{"post_id": p} for p in pids[:5]] + [{"post_id": pids[5], "moderation_action": "REMOVE"}]

    # Default (off): pure score order, p5 excluded
    off = svc.rank(uid, candidates=cands, limit=4)
    assert [it["post_id"] for it in off["items"]] == pids[:4]
    assert off["n_removed_by_moderation"] == 1

    # max_per_author=1, max_per_topic=2, limit=3 -> picks p0 (100,1), defers p1,p2; picks p3 (101,1); picks p4 (102,2)
    capped = svc.rank(uid, candidates=cands, limit=3, max_per_author=1, max_per_topic=2)
    assert [it["post_id"] for it in capped["items"]] == [pids[0], pids[3], pids[4]]
    assert [it["score"] for it in capped["items"]] == [10.0, 7.0, 6.0]

    # Backfill when limit=5 exceeds cap-passing items (3 pass, 2 deferred: p1, p2), and REMOVED p5 NEVER returns
    backfilled = svc.rank(uid, candidates=cands, limit=5, max_per_author=1, max_per_topic=2)
    assert [it["post_id"] for it in backfilled["items"]] == [pids[0], pids[3], pids[4], pids[1], pids[2]]
    assert pids[5] not in [it["post_id"] for it in backfilled["items"]]
    assert [it["score"] for it in backfilled["items"]] == [10.0, 7.0, 6.0, 9.0, 8.0]

    # Cache separates diversity caps
    cached = svc.rank(uid, candidates=cands, limit=3, max_per_author=1, max_per_topic=2)
    assert cached["cached"] is True
    assert [it["post_id"] for it in cached["items"]] == [pids[0], pids[3], pids[4]]

    # HTTP validation rejects <= 0 or non-int
    client = TestClient(create_app(svc))
    ok = client.post("/rank", json={"user_id": uid, "candidates": cands, "limit": 3,
                                    "max_per_author": 1, "max_per_topic": 2})
    assert ok.status_code == 200
    assert [it["post_id"] for it in ok.json()["items"]] == [pids[0], pids[3], pids[4]]
    assert client.post("/rank", json={"user_id": uid, "max_per_author": 0}).status_code == 422
    assert client.post("/rank", json={"user_id": uid, "max_per_topic": -1}).status_code == 422
    assert client.post("/rank", json={"user_id": uid, "max_per_author": True}).status_code == 422


def test_diversity_preserves_demote_in_degraded_fallback():
    cfg, obs, _ = _tiny_world(seed=19)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model=None)
    uid = int(obs["users"]["user_id"].iloc[0])
    posts = obs["posts"]
    eligible = posts[(posts["created_at"] < svc.as_of) & (posts["author_id"] != uid)].sort_values("created_at")
    pids = [int(p) for p in eligible["post_id"].tail(3).tolist()]  # oldest -> newest
    # Make all 3 same author; newest is DEMOTE
    for p in pids:
        svc.state.author_of[p] = 777
    cands = [
        {"post_id": pids[0]},
        {"post_id": pids[1]},
        {"post_id": pids[2], "moderation_action": "DEMOTE"},
    ]
    out = svc.rank(uid, candidates=cands, limit=3, max_per_author=1)
    assert out["degraded"] is True
    # Normal items (pids[1], pids[0]) before DEMOTE item (pids[2]); pids[1] passes cap, pids[0] deferred before pids[2]
    assert [it["post_id"] for it in out["items"]] == [pids[1], pids[0], pids[2]]
    assert out["items"][-1]["demoted"] is True

