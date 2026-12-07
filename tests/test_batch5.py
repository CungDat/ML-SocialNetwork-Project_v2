"""Tests for Batch 5: H1 (gateway + outbox), H2 (pilot + e2e), H3 (INTEGRATION.md), K1 (PhoBERT feedback)."""
from __future__ import annotations

import copy
import secrets

import httpx
import pytest
from fastapi.testclient import TestClient

from src.common.config import load_config
from tests.test_service_core import FakeScorer, make as make_mod_svc

MOD_TOKEN = "mod-" + secrets.token_hex(12)
MOD_BACKEND_TOKEN = "mbk-" + secrets.token_hex(12)
FEED_API_TOKEN = "fap-" + secrets.token_hex(12)
FEED_ADMIN_TOKEN = "fad-" + secrets.token_hex(12)
GW_TOKEN = "gwk-" + secrets.token_hex(12)


def _live_rec_cfg(tmp_path) -> dict:
    cfg = copy.deepcopy(load_config("recommendation"))
    cfg["mode"] = "live"
    cfg["live"]["db_path"] = str(tmp_path / "feed.sqlite")
    cfg["live"]["registry_dir"] = str(tmp_path / "registry")
    return cfg


# --- H1: Gateway + durable outbox + moderation changes sync --------------------

def test_h1_post_moderated_before_feed_review_appeal_edit_rescore_and_outage_recovery(tmp_path):
    from services.gateway.app import create_gateway_app
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.moderation.worker import Worker
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    # 1. Start moderation (with controllable scorer) + live feed
    scorer = FakeScorer(0.05)  # starts clean
    mod_svc = make_mod_svc(tmp_path / "mod", scorer)
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))

    feed_cfg = _live_rec_cfg(tmp_path)
    feed_store = LiveFeedStore(tmp_path / "feed.sqlite")
    feed_svc = LiveRecommendationService(feed_store, load_config("newsfeed"), feed_cfg)
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("author1", now - 1000)
    feed_svc.upsert_user("viewer1", now - 1000)

    gw_store = GatewayStore(tmp_path / "gateway.sqlite")
    gw_svc = GatewayService(
        gw_store, mod_http=mod_http, feed_http=feed_http,
        mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
        feed_api_token=FEED_API_TOKEN,
    )
    gw_http = TestClient(create_gateway_app(gw_svc, api_token=GW_TOKEN))
    gw_auth = {"Authorization": f"Bearer {GW_TOKEN}"}

    # Clean post goes through moderation -> ALLOW -> visible in feed; text NOT stored in feed DB
    r_clean = gw_http.post("/posts", json={
        "post_id": "p_clean", "author_id": "author1", "text": "chào buổi sáng mọi người",
        "topic": "general", "created_at": now - 100,
    }, headers=gw_auth)
    assert r_clean.status_code == 200
    assert r_clean.json()["moderation_action"] == "ALLOW"
    assert r_clean.json()["status"] == "synced"
    assert [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]] == ["p_clean"]
    # Verify text is never stored in feed SQLite
    raw_feed_bytes = (tmp_path / "feed.sqlite").read_bytes()
    assert "chào buổi sáng".encode("utf-8") not in raw_feed_bytes

    # Toxic post -> REVIEW -> hidden in feed (fail-closed)
    scorer.p = 0.97
    r_tox = gw_http.post("/posts", json={
        "post_id": "p_tox", "author_id": "author1", "text": "câu xúc phạm nặng",
        "topic": "general", "created_at": now - 90,
    }, headers=gw_auth)
    assert r_tox.status_code == 200
    assert r_tox.json()["moderation_action"] in ("REVIEW", "REMOVE")
    case_id = r_tox.json()["case_id"]
    assert "p_tox" not in [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]]

    # Moderator reviews p_tox as REMOVE -> sync updates feed -> still hidden
    mod_auth = {"Authorization": f"Bearer {MOD_TOKEN}"}
    assert mod_http.post(f"/cases/{case_id}/review", json={
        "action": "REMOVE", "label": "OFFENSIVE", "reason": "vi phạm", "moderator_id": "mod_1",
    }, headers=mod_auth).status_code == 200
    gw_http.post("/sync", headers=gw_auth)
    assert feed_svc.active_posts["p_tox"]["moderation_action"] == "REMOVE"

    # Appeal + overturn -> sync updates feed to ALLOW -> p_tox now visible!
    mod_bk_auth = {"Authorization": f"Bearer {MOD_BACKEND_TOKEN}"}
    ap = mod_http.post(f"/cases/{case_id}/appeal", json={"reason": "nhầm lẫn"}, headers=mod_bk_auth)
    assert ap.status_code == 201
    appeal_id = ap.json()["id"]
    assert mod_http.post(f"/appeals/{appeal_id}/resolve", json={
        "outcome": "overturned", "moderator_id": "mod_2", "reason": "duyệt lại hợp lệ",
    }, headers=mod_auth).status_code == 200
    gw_http.post("/sync", headers=gw_auth)
    assert feed_svc.active_posts["p_tox"]["moderation_action"] == "ALLOW"
    assert "p_tox" in [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]]

    # Temporary outage on moderation during edit (version 2) -> fail-closed (hidden while pending),
    # survives gateway restart, and succeeds when moderation comes back!
    class _DownHttp:
        def request(self, *args, **kwargs):
            raise httpx.ConnectError("moderation down")

    gw_svc._mod = _DownHttp()
    r_edit = gw_http.post("/posts", json={
        "post_id": "p_clean", "author_id": "author1", "text": "bài đã sửa phiên bản 2",
        "topic": "general", "created_at": now - 100, "content_version": 2,
    }, headers=gw_auth)
    assert r_edit.status_code == 202
    assert r_edit.json()["status"] == "pending_sync"
    # Fail-closed: p_clean is HIDDEN in feed while awaiting re-moderation!
    assert "p_clean" not in [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]]

    # Restart gateway from the same SQLite outbox with moderation back online (clean)
    scorer.p = 0.05
    gw_svc_restarted = GatewayService(
        GatewayStore(tmp_path / "gateway.sqlite"), mod_http=mod_http, feed_http=feed_http,
        mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
        feed_api_token=FEED_API_TOKEN,
    )
    gw_svc_restarted.flush()
    assert feed_svc.active_posts["p_clean"]["moderation_action"] == "ALLOW"
    assert "p_clean" in [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]]

    # Degraded moderation -> initially follows degraded decision; when worker rescores -> feed receives new action
    scorer.p = RuntimeError("model down")
    r_deg = gw_svc_restarted.submit_post("p_deg", "author1", "câu cần chấm lại", now - 80, topic="general")
    assert r_deg["status"] == "synced"
    # Scorer recovers -> moderation worker rescores to toxic (REVIEW) -> gateway syncs feed!
    scorer.p = 0.97
    assert Worker(mod_svc).run_once()
    gw_svc_restarted.sync_moderation_changes()
    assert feed_svc.active_posts["p_deg"]["moderation_action"] in ("REVIEW", "REMOVE")
    assert "p_deg" not in [it["post_id"] for it in feed_svc.rank("viewer1", now=now)["items"]]


# --- H2: tasks.py pilot + scripts/pilot_e2e.py ---------------------------------

def test_h2_pilot_command_and_pilot_e2e_script_exists_and_runs():
    import scripts.pilot_e2e as pilot_e2e
    import tasks

    assert hasattr(tasks, "cmd_pilot")
    tokens, generated = tasks.resolve_pilot_tokens({})
    assert set(tokens) == {
        "MODERATOR_TOKEN", "BACKEND_TOKEN",
        "RECOMMENDATION_API_TOKEN", "RECOMMENDATION_ADMIN_TOKEN", "GATEWAY_API_TOKEN",
    }
    assert all(len(v) >= 16 for v in tokens.values())
    assert len(set(tokens.values())) == len(tokens)
    assert set(generated) == set(tokens)

    # Full end-to-end check against real local uvicorn subprocesses with temp SQLite DBs & TF-IDF
    assert pilot_e2e.main([]) == 0


# --- H3: docs/INTEGRATION.md route coverage + README/OPERATIONS updates --------

def test_h3_integration_doc_covers_all_routes_and_links_in_readme_and_ops(tmp_path):
    from fastapi.routing import APIRoute
    from src.common.config import ROOT
    from services.gateway.app import create_gateway_app
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    doc_path = ROOT / "docs" / "INTEGRATION.md"
    assert doc_path.exists()
    doc = doc_path.read_text(encoding="utf-8")
    assert "```mermaid" in doc
    assert "DELETE /users/{user_id}" in doc
    assert "Retry-After" in doc

    mod_app = create_mod_app(make_mod_svc(tmp_path / "m", FakeScorer(0.1)), MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN)
    feed_app = create_live_app(
        LiveRecommendationService(LiveFeedStore(tmp_path / "f.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path)),
        api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN,
    )
    gw_app = create_gateway_app(
        GatewayService(GatewayStore(tmp_path / "g.sqlite"), None, None),
        api_token=GW_TOKEN,
    )

    missing = []
    for label, app in (("moderation", mod_app), ("live_feed", feed_app), ("gateway", gw_app)):
        for route in app.routes:
            if isinstance(route, APIRoute):
                for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                    sig = f"{method} {route.path}"
                    if sig not in doc:
                        missing.append(f"{label}: {sig}")
    assert not missing, f"Các route chưa có trong docs/INTEGRATION.md: {missing}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/INTEGRATION.md" in readme
    assert "pilot" in readme and "pilot_e2e.py" in readme

    ops = (ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    assert "docs/INTEGRATION.md" in ops and "RECOMMENDATION_MODE" in ops


