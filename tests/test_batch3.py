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
