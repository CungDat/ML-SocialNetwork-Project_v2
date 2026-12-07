"""Tests for Batch 4: Live newsfeed mode (G1-G5)."""
from __future__ import annotations

import copy
import secrets

import pytest
from fastapi.testclient import TestClient

from src.common.config import load_config
from src.newsfeed.features import FEATURES, FeatureState, build_features
from src.newsfeed.simulate import simulate

API_TOKEN = "api-" + secrets.token_hex(12)
ADMIN_TOKEN = "adm-" + secrets.token_hex(12)
API_AUTH = {"Authorization": f"Bearer {API_TOKEN}"}
ADMIN_AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _live_cfg(tmp_path) -> dict:
    cfg = copy.deepcopy(load_config("recommendation"))
    cfg["mode"] = "live"
    cfg["live"]["db_path"] = str(tmp_path / "live.sqlite")
    cfg["live"]["registry_dir"] = str(tmp_path / "registry")
    return cfg


# --- G1: Mode config, FeatureState extension, SQLite store, ingestion ----------

def test_mode_resolution_defaults_to_sim_and_rejects_unknown(monkeypatch):
    from services.recommendation.factory import resolve_mode

    cfg = load_config("recommendation")
    assert cfg["mode"] == "sim"
    monkeypatch.delenv("RECOMMENDATION_MODE", raising=False)
    assert resolve_mode(cfg) == "sim"
    monkeypatch.setenv("RECOMMENDATION_MODE", "live")
    assert resolve_mode(cfg) == "live"
    monkeypatch.setenv("RECOMMENDATION_MODE", "bogus")
    with pytest.raises(ValueError, match="mode"):
        resolve_mode(cfg)


def test_feature_state_incremental_string_ids_and_offline_bit_exact():
    # Offline bit-exact check
    nf_cfg = copy.deepcopy(load_config("newsfeed"))
    nf_cfg["sim"].update(n_users=15, n_posts=60, days=8, sessions_per_day=1.0, feed_size=4, mean_friends=3)
    nf_cfg["features"].update(warmup_days=2, val_days=1, test_days=1)
    obs = simulate(nf_cfg, seed=41)["observable"]
    t1 = build_features(obs, nf_cfg)
    t2 = build_features(obs, nf_cfg)
    assert t1.equals(t2)

    # Incremental string IDs (live)
    st = FeatureState(None, None, nf_cfg)
    st.add_post("p1", "u_author", "__unknown__", 1000)
    st.add_friendship("u_viewer", "u_author")
    st.add_impression("u_viewer", "p1")
    st.add_event("click", "u_viewer", "p1")
    row = dict(zip(FEATURES, st.row("u_viewer", "p1", 4600)))
    assert row["is_friend"] == 1
    assert row["post_age_h"] == pytest.approx(1.0)
    assert row["post_clicks"] == 1
    assert row["viewer_author_clicks"] == 1

    st.remove_friendship("u_viewer", "u_author")
    row2 = dict(zip(FEATURES, st.row("u_viewer", "p1", 4600)))
    assert row2["is_friend"] == 0


def test_g1_ingestion_idempotency_errors_and_restart_persistence(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    nf_cfg = load_config("newsfeed")
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, nf_cfg, rec_cfg)
    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))

    assert client.get("/health").json()["simulated"] is False
    assert client.get("/health").json()["mode"] == "live"

    # Upsert users & friendship
    assert client.put("/users/u1", json={"created_at": 1000}, headers=API_AUTH).status_code == 200
    assert client.put("/users/u2", json={"created_at": 1000}, headers=API_AUTH).status_code == 200
    assert client.put("/friendships", json={"user_a": "u1", "user_b": "u2", "created_at": 1010},
                      headers=API_AUTH).status_code == 200

    # Create post without topic -> unknown topic ("__unknown__")
    r_post = client.post("/posts", json={
        "post_id": "p1", "author_id": "u2", "created_at": 1020, "moderation_action": "ALLOW",
    }, headers=API_AUTH)
    assert r_post.status_code == 200
    assert r_post.json()["topic"] == rec_cfg["live"]["unknown_topic"]

    # Update moderation action
    assert client.patch("/posts/p1/moderation", json={"moderation_action": "DEMOTE"},
                        headers=API_AUTH).status_code == 200

    # Record impression & click idempotently (sending same event_id twice must NOT double-count)
    imp_body = {"event_id": "imp-1", "user_id": "u1", "post_id": "p1", "shown_at": 1100}
    assert client.post("/impressions", json=imp_body, headers=API_AUTH).json()["recorded"] is True
    assert client.post("/impressions", json=imp_body, headers=API_AUTH).json()["recorded"] is False

    ev_body = {"event_id": "ev-1", "user_id": "u1", "post_id": "p1", "type": "click", "at": 1110}
    assert client.post("/events", json=ev_body, headers=API_AUTH).json()["recorded"] is True
    assert client.post("/events", json=ev_body, headers=API_AUTH).json()["recorded"] is False

    # Missing user or post -> clear 404
    assert client.post("/events", json={
        "event_id": "ev-bad", "user_id": "u1", "post_id": "no-such-post", "type": "click", "at": 1120,
    }, headers=API_AUTH).status_code == 404

    before_row = svc.state.row("u1", "p1", 2000)

    # Restart: rebuild a fresh LiveRecommendationService from the same SQLite file -> identical FeatureState!
    store2 = LiveFeedStore(tmp_path / "live.sqlite")
    svc2 = LiveRecommendationService(store2, nf_cfg, rec_cfg)
    assert svc2.state.row("u1", "p1", 2000) == before_row

    # Delete post removes it from future candidates
    assert client.delete("/posts/p1", headers=API_AUTH).status_code == 200
    assert "p1" not in svc.active_posts
