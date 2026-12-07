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


# --- G2 & G3: Live ranking, fail-closed, pagination, logging, stats ------------

def test_g2_live_ranking_cold_start_heuristic_explain_fail_closed_diversity_demote_pagination(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    nf_cfg = load_config("newsfeed")
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, nf_cfg, rec_cfg)
    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))

    now = 1_700_000_000
    for uid in ("viewer", "a1", "a2", "a3"):
        client.put(f"/users/{uid}", json={"created_at": 1000}, headers=API_AUTH)
    client.put("/friendships", json={"user_a": "viewer", "user_b": "a1", "created_at": 1000}, headers=API_AUTH)

    # Posts:
    # - p_unmod: moderation_action=None -> excluded by fail_closed_unmoderated=True
    # - p_remove: REMOVE -> excluded
    # - p_demote: DEMOTE -> kept, penalized/demoted
    # - p1, p2 (a1, t1), p3 (a2, t2), p4 (a3, t3) -> ALLOW
    # - p_old: older than 48h -> excluded
    # - p_self: authored by viewer -> excluded
    posts = [
        ("p_unmod", "a1", "t1", now - 100, None),
        ("p_remove", "a1", "t1", now - 100, "REMOVE"),
        ("p_demote", "a1", "t1", now - 50, "DEMOTE"),
        ("p1", "a1", "t1", now - 200, "ALLOW"),
        ("p2", "a1", "t1", now - 300, "ALLOW"),
        ("p3", "a2", "t2", now - 400, "ALLOW"),
        ("p4", "a3", "t3", now - 500, "ALLOW"),
        ("p_old", "a2", "t2", now - 49 * 3600, "ALLOW"),
        ("p_self", "viewer", "t1", now - 100, "ALLOW"),
    ]
    for pid, aid, topic, ts, act in posts:
        assert client.post("/posts", json={
            "post_id": pid, "author_id": aid, "topic": topic, "created_at": ts, "moderation_action": act,
        }, headers=API_AUTH).status_code == 200

    # 1. Requesting ranker="model" with no promoted live model -> 422
    assert client.post("/rank", json={"user_id": "viewer", "now": now, "ranker": "model"},
                       headers=API_AUTH).status_code == 422

    # 2. Cold-start user (0 interactions) -> ranker_used == "newest", simulated == False, fail-closed excludes p_unmod & p_remove
    r_cold = client.post("/rank", json={"user_id": "viewer", "now": now, "limit": 10, "explain": True},
                         headers=API_AUTH)
    assert r_cold.status_code == 200
    body_cold = r_cold.json()
    assert body_cold["simulated"] is False
    assert body_cold["ranker_used"] == "newest"
    assert body_cold["n_removed_by_moderation"] == 2  # p_unmod + p_remove
    cold_ids = [it["post_id"] for it in body_cold["items"]]
    assert set(cold_ids) == {"p1", "p2", "p3", "p4", "p_demote"}
    assert cold_ids[-1] == "p_demote"  # DEMOTE pushed to end in newest mode
    assert all(it["reasons"] == [] for it in body_cold["items"])

    # 3. Give viewer 1 past interaction on another post -> default ranker switches to "heuristic" with term reasons
    client.post("/posts", json={"post_id": "p_hist", "author_id": "a1", "topic": "t1",
                                "created_at": now - 1000, "moderation_action": "ALLOW"}, headers=API_AUTH)
    client.post("/impressions", json={"event_id": "i-h", "user_id": "viewer", "post_id": "p_hist",
                                      "shown_at": now - 900}, headers=API_AUTH)
    client.post("/events", json={"event_id": "e-h", "user_id": "viewer", "post_id": "p_hist",
                                 "type": "click", "at": now - 890}, headers=API_AUTH)

    r_heur = client.post("/rank", json={
        "user_id": "viewer", "now": now, "limit": 2, "explain": True,
        "max_per_author": 1, "max_per_topic": 1,
    }, headers=API_AUTH)
    assert r_heur.status_code == 200
    body_h = r_heur.json()
    assert body_h["ranker_used"] == "heuristic"
    assert body_h["next_cursor"] is not None
    assert len(body_h["items"]) == 2
    # Diversity cap max_per_author=1 -> top-2 must have 2 distinct authors
    authors_top2 = {it["facts"]["author_id"] for it in body_h["items"]}
    assert len(authors_top2) == 2
    # Honest heuristic reasons (term contributions)
    assert len(body_h["items"][0]["reasons"]) == 3
    valid_terms = {"freshness", "log_post_clicks", "is_friend", "viewer_topic_share", "viewer_author_ctr"}
    assert all(r["group"] in valid_terms for r in body_h["items"][0]["reasons"])

    # 4. Stable pagination via next_cursor -> no duplicates across pages
    r_p2 = client.post("/rank", json={
        "user_id": "viewer", "now": now, "limit": 2, "cursor": body_h["next_cursor"],
    }, headers=API_AUTH)
    assert r_p2.status_code == 200
    body_p2 = r_p2.json()
    ids_p1 = [it["post_id"] for it in body_h["items"]]
    ids_p2 = [it["post_id"] for it in body_p2["items"]]
    assert len(ids_p2) == 2
    assert set(ids_p1).isdisjoint(ids_p2)

    # 5. G3: Log impressions & clicks tied to request_id and verify GET /stats
    req_id = body_h["request_id"]
    client.post("/impressions", json={
        "event_id": "imp-live-1", "request_id": req_id, "user_id": "viewer",
        "post_id": ids_p1[0], "position": 0, "shown_at": now + 5,
    }, headers=API_AUTH)
    client.post("/events", json={
        "event_id": "clk-live-1", "request_id": req_id, "user_id": "viewer",
        "post_id": ids_p1[0], "type": "click", "at": now + 10,
    }, headers=API_AUTH)

    st_resp = client.get("/stats", headers=ADMIN_AUTH)
    assert st_resp.status_code == 200
    stats = st_resp.json()
    assert stats["by_ranker"]["heuristic"]["feeds"] >= 1
    assert stats["by_ranker"]["heuristic"]["impressions"] == 1
    assert stats["by_ranker"]["heuristic"]["clicks"] == 1
    assert stats["by_ranker"]["newest"]["feeds"] == 1


# --- G4: Train live ranker & promote-feed --------------------------------------

def test_g4_train_live_ranker_refuses_too_little_data_and_trains_then_promotes(tmp_path):
    import json
    import scripts.promote_feed as promote_feed
    import scripts.train_live_ranker as train_live
    from services.recommendation.factory import build_live_service
    from services.recommendation.live_store import LiveFeedStore
    from src.newsfeed import live_registry
    import tasks

    db_path = tmp_path / "live.sqlite"
    reg_dir = tmp_path / "registry"
    store = LiveFeedStore(db_path)

    # 1. Empty/tiny DB -> exit code 2 (refused)
    store.upsert_user("u0", 1_700_000_000)
    assert train_live.main(["--db", str(db_path), "--registry", str(reg_dir)]) == 2
    assert live_registry.active_id(reg_dir) is None

    # 2. Populate synthetic live log with enough users/sessions/clicks spaced > label_window_s
    t0 = 1_700_000_000
    for i in range(8):
        store.upsert_user(f"u{i}", t0)
    for i in range(6):
        store.add_friendship(f"u{i}", f"u{i + 1}", t0)
    for p in range(20):
        store.create_post(f"p{p}", f"u{p % 8}", f"t{p % 4}", t0 + p * 10, "ALLOW")

    # 30 sessions spaced 2 hours apart (7200s > 3600s label_window_s), 4 impressions per session, 1-2 clicks each
    eid = 0
    for s in range(30):
        st = t0 + 10_000 + s * 7200
        uid = f"u{s % 8}"
        req_id = f"req-{s}"
        posts_in_s = [f"p{(s + j) % 20}" for j in range(4)]
        store.record_feed_request(req_id, uid, "heuristic", st, posts_in_s)
        for pos, pid in enumerate(posts_in_s):
            eid += 1
            store.record_impression(f"imp-{eid}", uid, pid, st, request_id=req_id, position=pos)
            if pos == 0 or (s % 2 == 0 and pos == 1):
                store.record_event(f"clk-{eid}", uid, pid, "click", st + 30, request_id=req_id)

    code = train_live.main([
        "--db", str(db_path), "--registry", str(reg_dir), "--bundle-id", "live-v1",
    ])
    assert code == 0
    # Must NOT auto-activate!
    assert live_registry.active_id(reg_dir) is None
    cand_dir = live_registry.candidate_dir(reg_dir, "live-v1")
    assert (cand_dir / "ranker.txt").exists() and (cand_dir / "metrics.json").exists()
    val_metrics = json.loads((cand_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "val" in val_metrics and "ndcg@10" in val_metrics["val"]

    # 3. promote-feed without --yes only prints, does NOT activate
    assert promote_feed.main(["live-v1", "--registry", str(reg_dir)]) == 0
    assert live_registry.active_id(reg_dir) is None

    # 4. promote-feed --yes activates live-v1, and LiveRecommendationService can now run ranker="model"
    assert promote_feed.main(["live-v1", "--yes", "--registry", str(reg_dir)]) == 0
    assert live_registry.active_id(reg_dir) == "live-v1"

    rec_cfg = _live_cfg(tmp_path)
    svc = build_live_service(rec_cfg=rec_cfg, newsfeed_cfg=load_config("newsfeed"))
    assert svc.model is not None and svc.model_id == "live-v1"
    ranked = svc.rank("u0", now=t0 + 20_000, limit=3, explain=True, ranker="model")
    assert ranked["ranker_used"] == "model"
    assert ranked["simulated"] is False

    # 5. Rollback --yes reverts to None
    assert promote_feed.main(["--rollback", "--yes", "--registry", str(reg_dir)]) == 0
    assert live_registry.active_id(reg_dir) is None

    # 6. tasks.py exposes promote-feed
    assert hasattr(tasks, "cmd_promote_feed")


# --- G5: Security, rate limit, body limit, user deletion, no leaks -------------

def test_g5_live_requires_tokens_and_enforces_role_separation(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    svc = LiveRecommendationService(LiveFeedStore(tmp_path / "live.sqlite"), load_config("newsfeed"), rec_cfg)

    # Missing or too-short tokens -> refuses startup
    with pytest.raises(ValueError, match="RECOMMENDATION_API_TOKEN"):
        create_live_app(svc, api_token="", admin_token=ADMIN_TOKEN)
    with pytest.raises(ValueError, match="RECOMMENDATION_API_TOKEN"):
        create_live_app(svc, api_token="short", admin_token=ADMIN_TOKEN)
    with pytest.raises(ValueError, match="RECOMMENDATION_ADMIN_TOKEN"):
        create_live_app(svc, api_token=API_TOKEN, admin_token="short")

    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))
    # Unauthenticated -> 401
    assert client.put("/users/u1", json={"created_at": 1_700_000_000}).status_code == 401
    assert client.get("/stats").status_code == 401
    # Wrong role token -> 401 (admin cannot use API-only endpoint and API cannot use admin endpoint)
    assert client.get("/stats", headers=API_AUTH).status_code == 401
    assert client.delete("/users/u1", headers=API_AUTH).status_code == 401
    assert client.put("/users/u1", json={"created_at": 1_700_000_000}, headers=ADMIN_AUTH).status_code == 401


def test_g5_body_limit_rate_limit_and_no_error_or_token_leak(tmp_path, caplog):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore
    from services.security import RateLimiter

    rec_cfg = _live_cfg(tmp_path)
    rec_cfg["limits"]["max_body_bytes"] = 256
    rec_cfg["live"]["rate_limit"]["max_requests_per_ip"] = 2
    rec_cfg["live"]["rate_limit"]["max_requests_per_user"] = 2
    svc = LiveRecommendationService(LiveFeedStore(tmp_path / "live.sqlite"), load_config("newsfeed"), rec_cfg)
    limiter = RateLimiter(window_s=60, max_keys=100)
    client = TestClient(
        create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN, rate_limiter=limiter),
        raise_server_exceptions=False,
    )

    # Body limit -> 413
    oversized = {"post_id": "p" * 300, "author_id": "u1", "created_at": 1_700_000_000}
    assert client.post("/posts", json=oversized, headers=API_AUTH).status_code == 413

    # Rate limit -> 429 with Retry-After
    assert client.put("/users/u1", json={"created_at": 1_700_000_000}, headers=API_AUTH).status_code == 200
    assert client.put("/users/u2", json={"created_at": 1_700_000_000}, headers=API_AUTH).status_code == 200
    r429 = client.put("/users/u3", json={"created_at": 1_700_000_000}, headers=API_AUTH)
    assert r429.status_code == 429
    assert int(r429.headers["Retry-After"]) >= 1

    # Unexpected error returns generic 500 without stack trace or tokens
    def _boom(*args, **kwargs):
        raise RuntimeError("secret-internal-detail-user-xyz")

    svc.stats = _boom  # type: ignore[method-assign]
    limiter2 = RateLimiter(window_s=60, max_keys=100)
    client2 = TestClient(
        create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN, rate_limiter=limiter2),
        raise_server_exceptions=False,
    )
    with caplog.at_level("WARNING"):
        r500 = client2.get("/stats", headers=ADMIN_AUTH)
    assert r500.status_code == 500
    assert "secret-internal-detail" not in r500.text
    assert "Traceback" not in r500.text
    assert API_TOKEN not in caplog.text and ADMIN_TOKEN not in caplog.text


def test_g5_delete_user_wipes_db_and_rebuilds_memory_counters(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, load_config("newsfeed"), rec_cfg)
    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))

    now = 1_700_000_000
    for uid in ("u_del", "u_keep"):
        client.put(f"/users/{uid}", json={"created_at": now - 1000}, headers=API_AUTH)
    client.put("/friendships", json={"user_a": "u_del", "user_b": "u_keep", "created_at": now - 900}, headers=API_AUTH)
    client.post("/posts", json={"post_id": "p_del", "author_id": "u_del", "topic": "t1",
                                "created_at": now - 500, "moderation_action": "ALLOW"}, headers=API_AUTH)
    client.post("/posts", json={"post_id": "p_keep", "author_id": "u_keep", "topic": "t1",
                                "created_at": now - 500, "moderation_action": "ALLOW"}, headers=API_AUTH)

    # u_del clicks p_keep, u_keep clicks p_del, and u_del requests a feed
    r_feed = client.post("/rank", json={"user_id": "u_del", "now": now}, headers=API_AUTH)
    assert r_feed.status_code == 200
    req_id = r_feed.json()["request_id"]
    client.post("/impressions", json={"event_id": "i1", "request_id": req_id, "user_id": "u_del",
                                      "post_id": "p_keep", "shown_at": now + 1}, headers=API_AUTH)
    client.post("/events", json={"event_id": "e1", "request_id": req_id, "user_id": "u_del",
                                 "post_id": "p_keep", "type": "click", "at": now + 2}, headers=API_AUTH)
    client.post("/impressions", json={"event_id": "i2", "user_id": "u_keep",
                                      "post_id": "p_del", "shown_at": now + 3}, headers=API_AUTH)
    assert svc.state._get("post_click", "p_keep") == 1
    assert "u_del" in svc.state.friends["u_keep"]

    # DELETE /users/u_del (admin token)
    del_resp = client.delete("/users/u_del", headers=ADMIN_AUTH)
    assert del_resp.status_code == 200 and del_resp.json() == {"user_id": "u_del", "deleted": True}

    # In-memory state reflects deletion immediately
    assert "u_del" not in svc.users
    assert "p_del" not in svc.active_posts
    assert "u_del" not in svc.state.friends["u_keep"]
    assert svc.state._get("post_click", "p_keep") == 0

    # DB rows for u_del are completely gone
    snap = store.load_all_for_replay()
    assert "u_del" not in snap["users"]
    assert all(p["post_id"] != "p_del" for p in snap["posts"])
    assert snap["friendships"] == []
    assert snap["impressions"] == []
    assert snap["events"] == []
    assert store.get_feed_request(req_id) is None

    # Deleting non-existent user -> 404
    assert client.delete("/users/u_del", headers=ADMIN_AUTH).status_code == 404


# --- Review #1: Cursor pagination must not repeat or skip when posts removed ---

def test_review1_cursor_pagination_no_duplicates_or_skips_when_post_removed(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, load_config("newsfeed"), rec_cfg)
    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))

    now = 1_700_000_000
    client.put("/users/u1", json={"created_at": now - 1000}, headers=API_AUTH)
    client.put("/users/a1", json={"created_at": now - 1000}, headers=API_AUTH)
    # 7 posts A..G (newest first: G, F, E, D, C, B, A)
    names = ["A", "B", "C", "D", "E", "F", "G"]
    for i, name in enumerate(names):
        client.post("/posts", json={
            "post_id": name, "author_id": "a1", "topic": "t1",
            "created_at": now - 700 + i * 10, "moderation_action": "ALLOW",
        }, headers=API_AUTH)

    # Page 1: G, F
    p1 = client.post("/rank", json={"user_id": "u1", "now": now, "limit": 2}, headers=API_AUTH).json()
    seen = [it["post_id"] for it in p1["items"]]
    assert seen == ["G", "F"]
    assert p1["next_cursor"] is not None

    # Remove E (the next item) between page 1 and page 2
    assert client.delete("/posts/E", headers=API_AUTH).status_code == 200

    # Walk all remaining pages
    cursor = p1["next_cursor"]
    while cursor is not None:
        page = client.post("/rank", json={"user_id": "u1", "now": now, "limit": 2, "cursor": cursor},
                           headers=API_AUTH).json()
        seen.extend(it["post_id"] for it in page["items"])
        cursor = page["next_cursor"]

    # Every non-deleted post appears exactly once, in order, no duplicates, no skips
    assert seen == ["G", "F", "D", "C", "B", "A"]


# --- Review #2: Promoted live model becomes default ranker for non-cold users --

def test_review2_promoted_model_is_default_ranker_and_reflected_in_health(tmp_path):
    import numpy as np
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    class _DummyLiveModel:
        def predict(self, table):
            return np.arange(len(table), dtype=float)

    rec_cfg = _live_cfg(tmp_path)
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(
        store, load_config("newsfeed"), rec_cfg, model=_DummyLiveModel(), model_id="live-v9",
    )
    assert svc.health()["default_ranker"] == "model"

    now = 1_700_000_000
    svc.upsert_user("u_cold", now - 1000)
    svc.upsert_user("u_warm", now - 1000)
    svc.upsert_user("a1", now - 1000)
    svc.create_post("p_hist", "a1", now - 900, topic="t1", moderation_action="ALLOW")
    svc.create_post("p1", "a1", now - 100, topic="t1", moderation_action="ALLOW")
    svc.record_impression("imp-1", "u_warm", "p_hist", now - 800)

    # Cold-start user without ranker -> still newest
    assert svc.rank("u_cold", now=now)["ranker_used"] == "newest"
    # Warm user without ranker -> uses promoted model!
    assert svc.rank("u_warm", now=now)["ranker_used"] == "model"
    # Explicit ranker="heuristic" -> stays heuristic
    assert svc.rank("u_warm", now=now, ranker="heuristic")["ranker_used"] == "heuristic"


# --- Review #3: Higher rate limits for single backend + /impressions/batch -----

def test_review3_higher_rate_limits_and_impressions_batch_idempotent(tmp_path):
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    shipped = load_config("recommendation")["live"]
    assert shipped["rate_limit"]["max_requests_per_ip"] >= 10000
    assert shipped["rate_limit"]["max_requests_per_user"] >= 600
    assert shipped["max_impression_batch"] >= 10

    rec_cfg = _live_cfg(tmp_path)
    rec_cfg["live"]["max_impression_batch"] = 3
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, load_config("newsfeed"), rec_cfg)
    client = TestClient(create_live_app(svc, api_token=API_TOKEN, admin_token=ADMIN_TOKEN))

    now = 1_700_000_000
    client.put("/users/u1", json={"created_at": now - 1000}, headers=API_AUTH)
    client.put("/users/a1", json={"created_at": now - 1000}, headers=API_AUTH)
    for pid in ("p1", "p2", "p3"):
        client.post("/posts", json={"post_id": pid, "author_id": "a1", "topic": "t1",
                                    "created_at": now - 500, "moderation_action": "ALLOW"}, headers=API_AUTH)

    # Exceeding configured max_impression_batch -> 422
    too_many = {"items": [
        {"event_id": f"e{i}", "user_id": "u1", "post_id": "p1", "shown_at": now} for i in range(4)
    ]}
    assert client.post("/impressions/batch", json=too_many, headers=API_AUTH).status_code == 422

    # Valid batch of 2
    batch1 = {"items": [
        {"event_id": "b1", "user_id": "u1", "post_id": "p1", "shown_at": now, "position": 0},
        {"event_id": "b2", "user_id": "u1", "post_id": "p2", "shown_at": now, "position": 1},
    ]}
    r1 = client.post("/impressions/batch", json=batch1, headers=API_AUTH)
    assert r1.status_code == 200 and r1.json() == {"recorded": 2, "duplicates": 0, "total": 2}
    assert svc.state._get("viewer_impression", "u1") == 2

    # Re-sending b2 + new b3 -> idempotent (1 new, 1 duplicate)
    batch2 = {"items": [
        {"event_id": "b2", "user_id": "u1", "post_id": "p2", "shown_at": now, "position": 1},
        {"event_id": "b3", "user_id": "u1", "post_id": "p3", "shown_at": now, "position": 2},
    ]}
    r2 = client.post("/impressions/batch", json=batch2, headers=API_AUTH)
    assert r2.status_code == 200 and r2.json() == {"recorded": 1, "duplicates": 1, "total": 2}
    assert svc.state._get("viewer_impression", "u1") == 3

    # Missing post in batch -> atomic rollback (404, neither item recorded)
    batch_bad = {"items": [
        {"event_id": "b4", "user_id": "u1", "post_id": "p1", "shown_at": now},
        {"event_id": "b5", "user_id": "u1", "post_id": "missing", "shown_at": now},
    ]}
    assert client.post("/impressions/batch", json=batch_bad, headers=API_AUTH).status_code == 404
    assert svc.state._get("viewer_impression", "u1") == 3


# --- Review #4: Corrupt active.json / model bundle degrades cleanly to heuristic

def test_review4_corrupt_active_model_does_not_crash_startup_and_reports_in_health(tmp_path):
    from services.recommendation.factory import build_live_service
    from src.newsfeed import live_registry

    rec_cfg = _live_cfg(tmp_path)
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)

    # Case A: corrupt active.json
    (reg_dir / "active.json").write_text("{not valid json", encoding="utf-8")
    svc_a = build_live_service(rec_cfg=rec_cfg, newsfeed_cfg=load_config("newsfeed"))
    assert svc_a.model is None
    h_a = svc_a.health()
    assert h_a["default_ranker"] == "heuristic"
    assert h_a["model"] == "error"
    assert h_a["model_error"]

    # Case B: active.json points to a missing/tampered candidate bundle
    (reg_dir / "active.json").write_text('{"active": "missing-bundle"}', encoding="utf-8")
    svc_b = build_live_service(rec_cfg=rec_cfg, newsfeed_cfg=load_config("newsfeed"))
    assert svc_b.model is None
    h_b = svc_b.health()
    assert h_b["default_ranker"] == "heuristic"
    assert h_b["model"] == "error"
    assert h_b["model_error"]
    _ = live_registry


# --- Review #5: Lock wraps DB write + memory update (no concurrent race) -------

def test_review5_concurrent_writes_and_delete_user_stay_consistent_with_db(tmp_path):
    import threading
    import time
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, load_config("newsfeed"), rec_cfg)

    now = 1_700_000_000
    for i in range(6):
        svc.upsert_user(f"u{i}", now - 1000)
    svc.create_post("p_keep", "u0", now - 500, topic="t1", moderation_action="ALLOW")
    for i in range(1, 4):
        svc.create_post(f"p_del_{i}", f"u{i}", now - 500, topic="t1", moderation_action="ALLOW")

    # Inject a brief pause inside load_all_for_replay to widen any lock-gap race deterministically
    real_replay = store.load_all_for_replay

    def slow_replay():
        snap = real_replay()
        time.sleep(0.03)
        return snap

    store.load_all_for_replay = slow_replay  # type: ignore[method-assign]

    errors: list[Exception] = []

    def writer(worker_id: int):
        try:
            for j in range(25):
                svc.record_impression(f"imp-{worker_id}-{j}", "u5", "p_keep", now + j)
                svc.record_event(f"clk-{worker_id}-{j}", "u5", "p_keep", "click", now + j + 1)
        except Exception as e:
            errors.append(e)

    def deleter():
        try:
            for i in range(1, 4):
                time.sleep(0.01)
                svc.delete_user(f"u{i}")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(w,)) for w in range(3)]
    threads.append(threading.Thread(target=deleter))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # Compare live in-memory FeatureState counters against a fresh rebuild from SQLite
    fresh = LiveRecommendationService(LiveFeedStore(tmp_path / "live.sqlite"), load_config("newsfeed"), rec_cfg)
    assert svc.state.row("u5", "p_keep", now + 100) == fresh.state.row("u5", "p_keep", now + 100)
    assert svc.state._get("post_click", "p_keep") == fresh.state._get("post_click", "p_keep")
    assert svc.state._get("viewer_impression", "u5") == fresh.state._get("viewer_impression", "u5")
    assert svc.users == fresh.users
    assert set(svc.active_posts) == set(fresh.active_posts)


# --- Review #6: Reuse baselines.TERMS & validate_heuristic ---------------------

def test_review6_live_heuristic_uses_baselines_terms_and_validates_config(tmp_path):
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    rec_cfg = _live_cfg(tmp_path)
    store = LiveFeedStore(tmp_path / "live.sqlite")

    # Unknown weight key must be rejected by validate_heuristic at startup
    bad_nf = copy.deepcopy(load_config("newsfeed"))
    bad_nf["heuristic"]["weights"]["bogus_term"] = 1.0
    with pytest.raises(ValueError):
        LiveRecommendationService(store, bad_nf, rec_cfg)

    # Subset of TERMS (only freshness + is_friend) must work without KeyError
    sub_nf = copy.deepcopy(load_config("newsfeed"))
    sub_nf["heuristic"]["weights"] = {"freshness": 1.0, "is_friend": 0.5}
    svc = LiveRecommendationService(store, sub_nf, rec_cfg)
    now = 1_700_000_000
    svc.upsert_user("u1", now - 1000)
    svc.upsert_user("a1", now - 1000)
    svc.create_post("p1", "a1", now - 100, topic="t1", moderation_action="ALLOW")
    out = svc.rank("u1", now=now, explain=True, ranker="heuristic")
    assert len(out["items"]) == 1
    assert {r["group"] for r in out["items"][0]["reasons"]} == {"freshness", "is_friend"}


# --- Review #7: Cap stored feed_requests length via config ---------------------

def test_review7_feed_requests_log_is_capped_and_pagination_stops_at_cap(tmp_path):
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    assert load_config("recommendation")["live"]["max_feed_log_items"] == 200

    rec_cfg = _live_cfg(tmp_path)
    rec_cfg["live"]["max_feed_log_items"] = 5
    store = LiveFeedStore(tmp_path / "live.sqlite")
    svc = LiveRecommendationService(store, load_config("newsfeed"), rec_cfg)

    now = 1_700_000_000
    svc.upsert_user("u1", now - 1000)
    svc.upsert_user("a1", now - 1000)
    for i in range(12):
        svc.create_post(f"p{i}", "a1", now - 500 + i, topic="t1", moderation_action="ALLOW")

    p1 = svc.rank("u1", now=now, limit=2)
    saved = store.get_feed_request(p1["request_id"])
    assert saved is not None and len(saved["items"]) == 5

    collected = [it["post_id"] for it in p1["items"]]
    cursor = p1["next_cursor"]
    while cursor is not None:
        page = svc.rank("u1", now=now, limit=2, cursor=cursor)
        collected.extend(it["post_id"] for it in page["items"])
        cursor = page["next_cursor"]
    assert len(collected) == 5
    assert collected == saved["items"]










