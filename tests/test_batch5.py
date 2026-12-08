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


# --- K1: Human feedback labels into train_phobert.py ---------------------------

def test_k1_phobert_feedback_merges_only_train_blocks_gold_and_saves_separate_dir(tmp_path, monkeypatch):
    import hashlib
    import json
    import pandas as pd
    import torch
    import torch.nn as nn
    from types import SimpleNamespace
    from src.data.preprocess import dedup_key, loose_key, normalize_text
    from src.moderation import evaluate as mod_eval
    from src.moderation import train_phobert

    pre = load_config("data")["preprocess"]

    def _df(rows):
        out = []
        for text, label in rows:
            cleaned = normalize_text(text, pre)
            out.append({
                "text": cleaned, "label": label, "source": "vihos",
                "_key": dedup_key(cleaned, pre), "_loose_key": loose_key(cleaned, pre),
            })
        return pd.DataFrame(out)

    splits = {
        "train": _df([("bài viết bình thường số một", 0), ("câu độc hại rất nặng một", 1),
                      ("bài viết bình thường số hai", 0), ("câu độc hại rất nặng hai", 1)]),
        "val": _df([("câu kiểm tra tập val sạch", 0), ("câu kiểm tra tập val độc", 1)]),
        "test": _df([("câu kiểm tra tập test sạch", 0), ("câu kiểm tra tập test độc", 1)]),
    }

    # Create a fake gold_test CSV in tmp_path (never touching real data/gold!)
    gold_test = tmp_path / "gold_test.csv"
    gold_test.write_text("text,label\nCâu trùng vàng tuyệt đối không vào train,OFFENSIVE\n", encoding="utf-8")

    # Create a feedback jsonl + manifest (same format as export_train_batch.py)
    fb_path = tmp_path / "train-batch-a.jsonl"
    fb_rows = [
        {"case_id": -1, "text": "Nhãn người mới tinh nên được thêm vào train", "moderation_label": "OFFENSIVE",
         "reviewed_at": "2026-12-07T00:00:00+00:00"},
        {"case_id": -2, "text": "câu trùng vàng tuyệt đối không vào train!!!", "moderation_label": "OFFENSIVE",
         "reviewed_at": "2026-12-07T00:00:00+00:00"},
        {"case_id": -3, "text": "câu kiểm tra tập val sạch", "moderation_label": "CLEAN",
         "reviewed_at": "2026-12-07T00:00:00+00:00"},
    ]
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fb_rows).encode("utf-8")
    fb_path.write_bytes(body)
    fb_path.with_suffix(".manifest.json").write_text(json.dumps({
        "file": fb_path.name, "sha256": hashlib.sha256(body).hexdigest(), "demo": False,
    }), encoding="utf-8")

    # 1. prepare_phobert_splits must add only the safe new row, dropping gold & val overlaps
    merged_splits, fb_info = train_phobert.prepare_phobert_splits(splits, [fb_path], [gold_test], demo=False)
    assert fb_info["data"]["n_feedback_added"] == 1
    assert fb_info["data"]["n_feedback_dropped_eval_overlap"] == 2
    assert len(merged_splits["train"]) == 5
    assert "vàng" not in " ".join(merged_splits["train"]["text"].tolist())

    # 2. Refuses to overwrite default models/phobert_vihos when training with feedback
    default_dir = train_phobert.ROOT / load_config("phobert")["output"]["checkpoint_dir"]
    with pytest.raises(ValueError, match="phobert_vihos"):
        train_phobert.run(smoke=False, feedback_paths=[fb_path], output_dir=default_dir, gold_paths=[gold_test])

    # 3. Full run() with tiny mocked transformer saves to separate output_dir with manifest & sha256
    class _TinyTok:
        def __call__(self, texts, **kw):
            return {"input_ids": [[1, 2, 3, 4] for _ in texts], "attention_mask": [[1, 1, 1, 1] for _ in texts]}

        def save_pretrained(self, d):
            (Path(d) / "tokenizer.json").write_text("{}", encoding="utf-8")

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, input_ids, attention_mask=None, labels=None):
            logits = self.head(self.emb(input_ids).mean(dim=1))
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return SimpleNamespace(logits=logits, loss=loss)

        def save_pretrained(self, d):
            torch.save(self.state_dict(), Path(d) / "pytorch_model.bin")

    from pathlib import Path
    ph_cfg = copy.deepcopy(load_config("phobert"))
    ph_cfg["train"].update(epochs=1, batch_size=2, max_steps=2, device="cpu", fp16=False)
    res_dir = tmp_path / "results"
    base_cfg = copy.deepcopy(load_config("base"))
    base_cfg["paths"].update(results=str(res_dir), smoke_results=str(res_dir / "smoke"))

    real_load = train_phobert.load_config
    monkeypatch.setattr(train_phobert, "load_config", lambda n: ph_cfg if n == "phobert" else real_load(n))
    real_eval_load = mod_eval.load_config
    monkeypatch.setattr(mod_eval, "load_config", lambda n: base_cfg if n == "base" else real_eval_load(n))
    monkeypatch.setattr(train_phobert, "build_vihos_splits", lambda: (splits, {}))
    monkeypatch.setattr(train_phobert, "segment_texts", lambda texts, seg="underthesea": texts)
    monkeypatch.setattr(train_phobert.AutoTokenizer, "from_pretrained", lambda *a, **k: _TinyTok())
    monkeypatch.setattr(train_phobert.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: _TinyModel())

    out_model_dir = tmp_path / "phobert_cand_v1"
    report_path = train_phobert.run(
        smoke=False, feedback_paths=[fb_path], output_dir=out_model_dir, demo=True, gold_paths=[gold_test],
    )
    assert report_path.exists()
    assert (out_model_dir / "pytorch_model.bin").exists()
    manifest = json.loads((out_model_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["weights_sha256"]) == 64
    assert manifest["data"]["n_feedback_added"] == 1
    assert manifest["auto_activated"] is False
    assert "expected_sha256_prefix" in manifest["activation_instructions"]


# --- Review #1-#4: Outbox versioning, durable hide, latest-action, 4xx/backoff -

def test_review5_1_stale_version_cannot_overwrite_newer_version_and_returns_409(tmp_path):
    from services.gateway.app import create_gateway_app
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    scorer = FakeScorer(0.05)
    mod_svc = make_mod_svc(tmp_path / "mod", scorer)
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)

    class _DownHttp:
        def request(self, *a, **k):
            raise httpx.ConnectError("down")

    gw_store = GatewayStore(tmp_path / "gw.sqlite")
    gw_svc = GatewayService(gw_store, mod_http=_DownHttp(), feed_http=feed_http,
                            mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
                            feed_api_token=FEED_API_TOKEN)
    gw_http = TestClient(create_gateway_app(gw_svc, api_token=GW_TOKEN))
    gw_auth = {"Authorization": f"Bearer {GW_TOKEN}"}

    # v1 pending while moderation is down
    r1 = gw_http.post("/posts", json={
        "post_id": "p1", "author_id": "a1", "text": "bản một sạch", "created_at": now - 100, "content_version": 1,
    }, headers=gw_auth)
    assert r1.status_code == 202

    # Moderation comes back toxic; v2 is submitted and synced as REVIEW
    gw_svc._mod = mod_http
    scorer.p = 0.97
    r2 = gw_http.post("/posts", json={
        "post_id": "p1", "author_id": "a1", "text": "bản hai độc hại", "created_at": now - 100, "content_version": 2,
    }, headers=gw_auth)
    assert r2.status_code == 200
    assert feed_svc.active_posts["p1"]["moderation_action"] in ("REVIEW", "REMOVE")

    # Flush must NOT execute stale v1 job to overwrite v2 with ALLOW
    scorer.p = 0.05
    gw_svc.flush()
    assert feed_svc.active_posts["p1"]["moderation_action"] in ("REVIEW", "REMOVE")

    # Submitting older version v1 via POST /posts must return 409
    r_stale = gw_http.post("/posts", json={
        "post_id": "p1", "author_id": "a1", "text": "bản một cũ", "created_at": now - 100, "content_version": 1,
    }, headers=gw_auth)
    assert r_stale.status_code == 409


def test_review5_2_durable_hide_on_edit_when_feed_temporarily_down(tmp_path):
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    scorer = FakeScorer(0.05)
    mod_svc = make_mod_svc(tmp_path / "mod", scorer)
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)
    gw_store = GatewayStore(tmp_path / "gw.sqlite")
    gw_svc = GatewayService(gw_store, mod_http=mod_http, feed_http=feed_http,
                            mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
                            feed_api_token=FEED_API_TOKEN)

    # v1 clean -> ALLOW
    assert gw_svc.submit_post("p1", "a1", "bản một sạch", now - 100, content_version=1)["moderation_action"] == "ALLOW"
    assert feed_svc.active_posts["p1"]["moderation_action"] == "ALLOW"

    class _DownHttp:
        def request(self, *a, **k):
            raise httpx.ConnectError("down")

    # Both feed & mod down during v2 edit -> durable outbox records needs_hide
    gw_svc._feed = _DownHttp()
    gw_svc._mod = _DownHttp()
    res = gw_svc.submit_post("p1", "a1", "bản hai đang chờ", now - 100, content_version=2)
    assert res["status"] == "pending_sync"

    # Feed comes back while moderation is STILL down -> flush must HIDE p1 in feed BEFORE moderation succeeds!
    gw_svc._feed = feed_http
    gw_svc.flush_outbox(ignore_backoff=True)
    assert feed_svc.active_posts["p1"]["moderation_action"] is None


def test_review5_3_latest_change_wins_when_feed_temporarily_down(tmp_path):
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    scorer = FakeScorer(0.97)
    mod_svc = make_mod_svc(tmp_path / "mod", scorer)
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)
    gw_store = GatewayStore(tmp_path / "gw.sqlite")
    gw_svc = GatewayService(gw_store, mod_http=mod_http, feed_http=feed_http,
                            mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
                            feed_api_token=FEED_API_TOKEN)

    # Submit flagged post -> REVIEW -> moderator sets ALLOW -> feed is ALLOW
    r = gw_svc.submit_post("p1", "a1", "câu cần duyệt", now - 100)
    cid = r["case_id"]
    mod_auth = {"Authorization": f"Bearer {MOD_TOKEN}"}
    mod_bk = {"Authorization": f"Bearer {MOD_BACKEND_TOKEN}"}
    mod_http.post(f"/cases/{cid}/review", json={
        "action": "REMOVE", "label": "OFFENSIVE", "reason": "xóa", "moderator_id": "m1",
    }, headers=mod_auth)

    # Feed goes down during REMOVE sync
    class _DownHttp:
        def request(self, *a, **k):
            raise httpx.ConnectError("feed down")

    gw_svc._feed = _DownHttp()
    # Suppose feed was ALLOW before; now REMOVE is synced while feed is down -> pending REMOVE
    feed_svc.update_post_moderation("p1", "ALLOW")
    gw_store.mark_done(0, "p1", 1, "ALLOW")  # simulate last_action == ALLOW
    gw_svc.sync_moderation_changes()
    # Repeated polling while feed is down must keep only 1 pending sync_action
    gw_svc.sync_moderation_changes()
    assert gw_store.pending_count() == 1

    # While REMOVE is still pending, appeal is overturned -> ALLOW!
    ap = mod_http.post(f"/cases/{cid}/appeal", json={"reason": "nhầm"}, headers=mod_bk).json()
    mod_http.post(f"/appeals/{ap['id']}/resolve", json={
        "outcome": "overturned", "moderator_id": "m2", "reason": "đúng là sạch",
    }, headers=mod_auth)
    gw_svc.sync_moderation_changes()
    assert gw_store.pending_count() == 1

    # Feed comes back -> flushing must end with ALLOW (NOT stale REMOVE!)
    gw_svc._feed = feed_http
    gw_svc.flush_outbox(ignore_backoff=True)
    assert feed_svc.active_posts["p1"]["moderation_action"] == "ALLOW"
    assert gw_store.pending_count() == 0


def test_review5_4_permanent_4xx_marks_failed_wipes_text_and_returns_4xx_to_backend(tmp_path):
    from services.gateway.app import create_gateway_app
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    mod_svc = make_mod_svc(tmp_path / "mod", FakeScorer(0.05))
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)
    gw_store = GatewayStore(tmp_path / "gw.sqlite")
    gw_svc = GatewayService(gw_store, mod_http=mod_http, feed_http=feed_http,
                            mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
                            feed_api_token=FEED_API_TOKEN)
    gw_http = TestClient(create_gateway_app(gw_svc, api_token=GW_TOKEN))
    gw_auth = {"Authorization": f"Bearer {GW_TOKEN}"}

    # 1. Moderation 422 (empty text) must return 422 to backend (NOT 202), mark failed, wipe text, count in /health
    r_bad = gw_http.post("/posts", json={
        "post_id": "p_bad", "author_id": "a1", "text": "   ", "created_at": now - 100,
    }, headers=gw_auth)
    assert r_bad.status_code == 422
    h = gw_http.get("/health").json()
    assert h["pending_outbox"] == 0
    assert h["failed_outbox"] == 1

    # 2. Syncing a post already deleted in feed (PATCH 404) must finish cleanly instead of retrying forever
    gw_svc.submit_post("p_gone", "a1", "bài sẽ bị xóa", now - 100)
    feed_svc.delete_post("p_gone")
    gw_store.enqueue_sync_action("p_gone", 1, "REMOVE")
    gw_svc.flush_outbox(ignore_backoff=True)
    assert gw_store.pending_count() == 0


def test_review5_5_gateway_delete_post_and_author_wipes_text_and_prevents_recreation(tmp_path):
    from services.gateway.app import create_gateway_app
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    mod_svc = make_mod_svc(tmp_path / "mod", FakeScorer(0.05))
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)
    feed_svc.upsert_user("a2", now - 1000)

    class _DownHttp:
        def request(self, *a, **k):
            raise httpx.ConnectError("down")

    gw_store = GatewayStore(tmp_path / "gw.sqlite")
    gw_svc = GatewayService(
        gw_store, mod_http=_DownHttp(), feed_http=feed_http,
        mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
        feed_api_token=FEED_API_TOKEN, feed_admin_token=FEED_ADMIN_TOKEN,
    )
    gw_http = TestClient(create_gateway_app(gw_svc, api_token=GW_TOKEN))
    gw_auth = {"Authorization": f"Bearer {GW_TOKEN}"}

    # Pending post with secret text while moderation is down
    secret_text = "văn bản riêng tư cần xóa sạch 987654"
    r1 = gw_http.post("/posts", json={
        "post_id": "p_secret", "author_id": "a1", "text": secret_text, "created_at": now - 100,
    }, headers=gw_auth)
    assert r1.status_code == 202

    # DELETE /posts/p_secret cancels pending job, wipes text, prevents recreation even after flush
    assert gw_http.delete("/posts/p_secret", headers=gw_auth).status_code == 200
    gw_svc._mod = mod_http
    gw_svc.flush(ignore_backoff=True)
    assert "p_secret" not in feed_svc.active_posts
    # Recreating deleted post -> 409
    assert gw_http.post("/posts", json={
        "post_id": "p_secret", "author_id": "a1", "text": "tạo lại", "created_at": now - 90,
    }, headers=gw_auth).status_code == 409

    # DELETE /authors/a2 deletes author & their posts in feed durably even if feed was down at first
    assert gw_http.post("/posts", json={
        "post_id": "p_a2", "author_id": "a2", "text": "bài của a2", "created_at": now - 80,
    }, headers=gw_auth).status_code == 200
    assert "p_a2" in feed_svc.active_posts
    gw_svc._feed = _DownHttp()
    r_del_a = gw_http.delete("/authors/a2", headers=gw_auth)
    assert r_del_a.status_code == 200 and r_del_a.json()["status"] == "pending_delete"
    gw_svc._feed = feed_http
    gw_svc.flush(ignore_backoff=True)
    assert "a2" not in feed_svc.users
    assert "p_a2" not in feed_svc.active_posts


def test_review5_6_train_phobert_checkpoint_dir_is_relative_when_inside_repo():
    from src.common.config import ROOT
    from src.moderation import train_phobert

    inside = ROOT / "models" / "phobert_feedback_demo"
    assert train_phobert._display_path(inside) == "models/phobert_feedback_demo"


def test_review5_8_integration_doc_request_examples_validate_against_pydantic():
    import json
    import re
    from src.common.config import ROOT
    from services.gateway.app import GatewayPostIn
    from services.moderation.app import AppealIn, ModerateIn, ReportIn, ResolveIn, ReviewIn
    from services.recommendation.app import (
        EventIn,
        FriendshipIn,
        ImpressionBatchIn,
        LiveRankIn,
        PostCreateIn,
        PostModerationIn,
        UserUpsertIn,
    )

    doc = (ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8")
    # Every tagged example block `<!-- schema:ModelName -->\n```json\n{...}\n```` must validate cleanly
    models = {
        "GatewayPostIn": GatewayPostIn,
        "ModerateIn": ModerateIn,
        "ReportIn": ReportIn,
        "AppealIn": AppealIn,
        "ReviewIn": ReviewIn,
        "ResolveIn": ResolveIn,
        "UserUpsertIn": UserUpsertIn,
        "FriendshipIn": FriendshipIn,
        "PostCreateIn": PostCreateIn,
        "PostModerationIn": PostModerationIn,
        "ImpressionBatchIn": ImpressionBatchIn,
        "EventIn": EventIn,
        "LiveRankIn": LiveRankIn,
    }
    pattern = re.compile(r"<!--\s*schema:(\w+)\s*-->\s*```json\s*(\{.*?\})\s*```", re.DOTALL)
    found = pattern.findall(doc)
    assert len(found) >= len(models), f"Thiếu ví dụ gắn schema trong INTEGRATION.md: {len(found)} < {len(models)}"
    seen_models = set()
    for name, raw_json in found:
        assert name in models, f"Schema không tồn tại: {name}"
        models[name].model_validate(json.loads(raw_json))
        seen_models.add(name)
    assert seen_models == set(models)
    # Also verify 202, 409, and gateway DELETE endpoints are documented
    assert "DELETE /posts/{post_id}" in doc
    assert "DELETE /authors/{author_id}" in doc
    assert "pending_sync" in doc and "409" in doc


# --- Review 6: Short backoff for restrictive jobs & 401/403 retryable ----------

def test_review6_1_restrictive_jobs_never_backoff_past_worker_tick(tmp_path):
    import time
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService

    class _DownHttp:
        def request(self, *a, **k):
            raise httpx.ConnectError("feed down")

    store = GatewayStore(tmp_path / "gw.sqlite")
    svc = GatewayService(store, mod_http=_DownHttp(), feed_http=_DownHttp(),
                         mod_backend_token=MOD_BACKEND_TOKEN, feed_api_token=FEED_API_TOKEN)

    # Seed an existing post v1, then enqueue restrictive v2 edit (needs_hide=True) and delete_post
    store.upsert_post_and_enqueue("p1", "a1", "t1", 1_700_000_000, 1, {
        "author_id": "a1", "text": "v1", "topic": "t1", "created_at": 1_700_000_000,
        "needs_hide": False, "moderated_action": "ALLOW", "case_id": 1,
    })
    store.mark_done(1, "p1", 1, "ALLOW")

    # Simulate 6 consecutive failures on restrictive jobs (edit hide, REMOVE sync, delete_post)
    j_hide = store.upsert_post_and_enqueue("p1", "a1", "t1", 1_700_000_000, 2, {
        "author_id": "a1", "text": "v2", "topic": "t1", "created_at": 1_700_000_000,
        "needs_hide": True, "moderated_action": None, "case_id": None,
    })
    j_del = store.enqueue_delete_post("p_del")

    for _ in range(6):
        svc.flush_outbox(ignore_backoff=True)

    now = time.time()
    for jid in (j_hide, j_del):
        job = store.get_job(jid)
        assert job is not None and job["status"] == "pending"
        assert job["next_attempt_at"] - now <= 2.5, f"Backoff quá dài cho việc hạn chế: {job['next_attempt_at'] - now}s"


def test_review6_2_401_403_are_retried_not_dropped_and_reported_in_health(tmp_path):
    from services.gateway.outbox import GatewayStore
    from services.gateway.service import GatewayService
    from services.moderation.app import create_app as create_mod_app
    from services.recommendation.app import create_live_app
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore

    mod_svc = make_mod_svc(tmp_path / "mod", FakeScorer(0.05))
    mod_http = TestClient(create_mod_app(mod_svc, MOD_TOKEN, backend_token=MOD_BACKEND_TOKEN))
    feed_svc = LiveRecommendationService(LiveFeedStore(tmp_path / "feed.sqlite"), load_config("newsfeed"), _live_rec_cfg(tmp_path))
    feed_http = TestClient(create_live_app(feed_svc, api_token=FEED_API_TOKEN, admin_token=FEED_ADMIN_TOKEN))

    now = 1_700_000_000
    feed_svc.upsert_user("a1", now - 1000)

    store = GatewayStore(tmp_path / "gw.sqlite")
    gw = GatewayService(store, mod_http=mod_http, feed_http=feed_http,
                        mod_backend_token=MOD_BACKEND_TOKEN, mod_moderator_token=MOD_TOKEN,
                        feed_api_token=FEED_API_TOKEN, feed_admin_token=FEED_ADMIN_TOKEN)

    assert gw.submit_post("p1", "a1", "bài sạch", now - 100)["moderation_action"] == "ALLOW"

    # Simulate temporary wrong feed token (401) during REMOVE sync & delete_post
    gw._feed_headers = {"Authorization": "Bearer wrong-token-1234567890"}
    store.enqueue_sync_action("p1", 1, "REMOVE")
    gw.flush_outbox(ignore_backoff=True)

    # Must NOT be permanently dropped! Still pending + counted in retrying_outbox, failed_outbox == 0
    h = gw.health()
    assert h["pending_outbox"] == 1
    assert h["retrying_outbox"] == 1
    assert h["failed_outbox"] == 0

    # Fix token -> next flush applies REMOVE cleanly!
    gw._feed_headers = {"Authorization": f"Bearer {FEED_API_TOKEN}"}
    gw.flush_outbox(ignore_backoff=True)
    assert feed_svc.active_posts["p1"]["moderation_action"] == "REMOVE"
    assert gw.health()["pending_outbox"] == 0
    assert gw.health()["retrying_outbox"] == 0








