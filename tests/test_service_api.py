"""Slice 3.2: hợp đồng HTTP, hàng đợi moderator, review. Văn bản và từ điển ở đây là dữ liệu giả cho test."""
import copy
import json
import secrets
import threading

import pytest

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402
from services.moderation.app import create_app  # noqa: E402
from services.moderation.service import validate_service_config  # noqa: E402
from services.moderation.store import Store  # noqa: E402
from tests.test_service_core import FakeScorer, make  # noqa: E402

TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GOOD_REVIEW = {"action": "REMOVE", "label": "HATE", "reason": "đúng là thù ghét", "moderator_id": "mod1"}


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def build(tmp_path, p=0.97, status="placeholder", token=TOKEN):
    clock = Clock()
    scorer = FakeScorer(p)
    svc = make(tmp_path, scorer, status=status, store=Store(tmp_path / "m.sqlite3", clock=clock))
    return TestClient(create_app(svc, token)), svc, scorer, clock


def post(client, cid="c1", text="chào bạn", **extra):
    return client.post("/moderate", json={"content_id": cid, "text": text, **extra})


# --- /moderate -----------------------------------------------------------------

def test_moderate_contract(tmp_path):
    client, *_ = build(tmp_path)
    r = post(client)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"case_id", "action", "label", "zone", "p_toxic", "degraded", "queued", "replayed",
                         "review", "final_action", "trace"}
    assert body["action"] == body["final_action"] == "REVIEW" and body["queued"] and body["review"] is None


def test_replay_and_conflict(tmp_path):
    client, *_ = build(tmp_path)
    first = post(client).json()
    again = post(client)
    assert again.status_code == 200 and again.json()["replayed"] and again.json()["case_id"] == first["case_id"]
    assert post(client, text="khác").status_code == 409


@pytest.mark.parametrize("body", [
    {}, {"content_id": "c"}, {"text": "a"},
    {"content_id": "c", "text": ""}, {"content_id": "c", "text": "a" * 2001},
    {"content_id": 5, "text": "a"}, {"content_id": "c", "text": "a", "content_version": "1"},
    {"content_id": "c", "text": "a", "is_new_account": "false"},
    {"content_id": "c", "text": "a", "content_version": 0},
    {"content_id": "c", "text": "a", "extra": 1},
])
def test_bad_requests_are_422_without_echoing_text(tmp_path, body):
    client, svc, *_ = build(tmp_path)
    r = client.post("/moderate", json=body)
    assert r.status_code == 422, r.text
    assert "a" * 50 not in r.text
    assert svc.store.count("moderation_cases") == 0


@pytest.mark.parametrize("raw", [
    b'{"content_id": "c", "text": "a\\ud800"}', b'{"content_id": "c", "text": 5, "x": "\\ud800"}',
    b'{"content_id": "c", "text": "a", "\\ud800": 1}', b"not json", b"[1]", b"[" * 100_000,
])
def test_hostile_bodies_never_500(tmp_path, raw):
    client, *_ = build(tmp_path)
    r = client.post("/moderate", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 413, 422), r.text


@pytest.mark.parametrize("field", ["reason", "moderator_id"])
def test_review_with_broken_unicode_is_422(tmp_path, field):
    client, svc, *_ = build(tmp_path)
    cid = post(client).json()["case_id"]
    body = {**GOOD_REVIEW, field: "MARK"}
    raw = json.dumps(body).replace("MARK", "\\ud800").encode()
    r = client.post(f"/cases/{cid}/review", content=raw, headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    assert svc.store.count("reviews") == 0


def test_store_failure_is_503_without_internal_detail(tmp_path):
    client, svc, *_ = build(tmp_path)
    (tmp_path / "m.sqlite3").write_bytes(b"garbage" * 500)
    for suffix in ("-wal", "-shm"):
        (tmp_path / f"m.sqlite3{suffix}").unlink(missing_ok=True)
    r = post(client)
    assert r.status_code == 503 and "sqlite" not in r.text.lower() and str(tmp_path) not in r.text


# --- /health -------------------------------------------------------------------

def test_health_reports_model_and_threshold_status(tmp_path):
    client, _, scorer, _ = build(tmp_path, p=0.1)
    assert client.get("/health").json() == {"status": "ok", "model": "ok", "thresholds_status": "placeholder",
                                            "n_rules": 2, "breaker": "closed", "model_version": "fake_v1",
                                            "jobs": {"pending": 0, "dead": 0}, "backend_auth": False}
    scorer.p = RuntimeError("down")
    post(client, "a")
    assert client.get("/health").json()["model"] == "degraded"
    scorer.p = 0.1
    post(client, "b")
    assert client.get("/health").json()["model"] == "ok"


def test_health_without_scorer_is_degraded(tmp_path):
    client = TestClient(create_app(make(tmp_path, None), None))
    assert client.get("/health").json()["model"] == "degraded"


# --- xác thực ------------------------------------------------------------------

MOD_CALLS = [("get", "/queue", None), ("get", "/cases/1", None), ("post", "/cases/1/review", GOOD_REVIEW)]


@pytest.mark.parametrize("method,url,body", MOD_CALLS)
@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Bearer sai"}, {"Authorization": TOKEN}, {"Authorization": f"Basic {TOKEN}"},
    {"Authorization": f"Bearer {TOKEN}x"}, {"Authorization": "Bearer é".encode("utf-8")},
])
def test_moderator_endpoints_need_the_token(tmp_path, method, url, body, headers):
    client, svc, *_ = build(tmp_path)
    post(client)
    r = client.request(method, url, json=body, headers=headers)
    assert r.status_code == 401 and "chào" not in r.text
    assert svc.store.count("reviews") == 0


@pytest.mark.parametrize("token", [None, "", "   ", "ngan"])
@pytest.mark.parametrize("method,url,body", MOD_CALLS)
def test_moderator_endpoints_are_off_without_a_configured_token(tmp_path, token, method, url, body):
    client, svc, *_ = build(tmp_path, token=token)
    post(client)
    for headers in ({}, {"Authorization": f"Bearer {token or ''}"}):
        assert client.request(method, url, json=body, headers=headers).status_code == 503
    assert svc.store.count("reviews") == 0


# --- hàng đợi ------------------------------------------------------------------

def test_queue_orders_by_severity_confidence_and_age(tmp_path):
    client, _, scorer, clock = build(tmp_path)
    scorer.p = 0.91
    post(client, "old_offensive", "chào")          # OFFENSIVE
    clock.t += 3600 * 72
    scorer.p = 0.92
    post(client, "new_offensive", "chào nhé")      # OFFENSIVE
    post(client, "new_hate", "đồ xyzzy")           # HATE
    scorer.p = 0.1
    post(client, "clean", "tạm biệt")              # không vào hàng đợi
    body = client.get("/queue", headers=AUTH).json()
    assert body["total"] == 3
    assert [i["content_id"] for i in body["items"]] == ["old_offensive", "new_hate", "new_offensive"]
    top = body["items"][0]
    q = load_config("service")["queue"]
    want = q["severity"]["OFFENSIVE"] * 0.91 * (1 + 72 / q["age_scale_hours"])
    assert top["priority"] == pytest.approx(want) and top["age_hours"] == pytest.approx(72)
    assert top["text"] == "chào" and top["action"] == "REVIEW"


def test_queue_uses_floor_when_probability_is_missing(tmp_path):
    client, _, scorer, _ = build(tmp_path)
    scorer.p = RuntimeError("down")
    post(client, "h", "đồ xyzzy")
    item = client.get("/queue", headers=AUTH).json()["items"][0]
    q = load_config("service")["queue"]
    assert item["p_toxic"] is None and item["degraded"]
    assert item["priority"] == pytest.approx(q["severity"]["HATE"] * q["p_floor"])


def test_queue_pagination_and_limits(tmp_path):
    client, *_ = build(tmp_path)
    for i in range(5):
        post(client, f"c{i}")
    page = client.get("/queue?limit=2&offset=2", headers=AUTH).json()
    assert page["total"] == 5 and [i["content_id"] for i in page["items"]] == ["c2", "c3"]
    for bad in ("limit=0", "limit=101", "limit=-1", "offset=-1", "limit=x", f"offset={2**70}"):
        assert client.get(f"/queue?{bad}", headers=AUTH).status_code == 422, bad


@pytest.mark.parametrize("mutate", [
    lambda c: c["queue"]["severity"].pop("HATE"),
    lambda c: c["queue"]["severity"].update(HATE=0),
    lambda c: c["queue"].update(p_floor=0),
    lambda c: c["queue"].update(p_floor=1.5),
    lambda c: c["queue"].update(age_scale_hours=0),
    lambda c: c["queue"].update(default_limit=500),
    lambda c: c["review"].update(actions=["ALLOW", "NOPE"]),
])
def test_unsafe_queue_config_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


# --- case + review -------------------------------------------------------------

def test_case_detail_and_review_flow(tmp_path):
    client, *_ = build(tmp_path)
    cid = post(client, text="đồ xyzzy").json()["case_id"]
    detail = client.get(f"/cases/{cid}", headers=AUTH).json()
    assert detail["status"] == "open" and detail["text"] == "đồ xyzzy" and detail["review"] is None
    assert len(detail["decisions"]) == 1

    r = client.post(f"/cases/{cid}/review", json=GOOD_REVIEW, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["status"] == "resolved" and r.json()["review"]["action"] == "REMOVE"
    assert r.json()["decisions"] == detail["decisions"]  # quyết định máy không đổi
    assert client.get("/queue", headers=AUTH).json()["total"] == 0

    replay = post(client, text="đồ xyzzy").json()
    assert replay["action"] == "REVIEW" and replay["final_action"] == "REMOVE" and not replay["queued"]
    assert replay["review"] == {"action": "REMOVE", "label": "HATE"}

    assert client.post(f"/cases/{cid}/review", json=GOOD_REVIEW, headers=AUTH).status_code == 409


def test_review_of_never_queued_or_missing_case(tmp_path):
    client, *_ = build(tmp_path, p=0.1)
    cid = post(client).json()["case_id"]
    assert client.post(f"/cases/{cid}/review", json=GOOD_REVIEW, headers=AUTH).status_code == 409
    assert client.post("/cases/999/review", json=GOOD_REVIEW, headers=AUTH).status_code == 404
    assert client.get("/cases/999", headers=AUTH).status_code == 404
    for bad in (0, -1, 2**70, "x"):
        assert client.get(f"/cases/{bad}", headers=AUTH).status_code == 422, bad


@pytest.mark.parametrize("patch", [
    {"action": "REVIEW"}, {"action": "NOPE"}, {"label": "NOPE"}, {"label": "CLEAN", "action": "REMOVE"},
    {"reason": ""}, {"reason": "  "}, {"reason": "a" * 1001}, {"moderator_id": ""},
    {"moderator_id": "m" * 101}, {"moderator_id": 3}, {"extra": 1},
])
def test_invalid_review_rejected_and_case_stays_open(tmp_path, patch):
    client, svc, *_ = build(tmp_path)
    cid = post(client).json()["case_id"]
    r = client.post(f"/cases/{cid}/review", json={**GOOD_REVIEW, **patch}, headers=AUTH)
    assert r.status_code == 422, r.text
    assert svc.store.count("reviews") == 0 and svc.store.get_case(cid)["status"] == "open"


def test_two_moderators_at_once_only_one_wins(tmp_path):
    client, svc, *_ = build(tmp_path)
    cid = post(client).json()["case_id"]
    n, results = 6, []
    barrier = threading.Barrier(n)

    def go(i):
        barrier.wait(10)
        try:
            svc.review(cid, "ALLOW", "CLEAN", "ổn", f"mod{i}")
            results.append("ok")
        except Exception as e:
            results.append(type(e).__name__)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert sorted(results) == ["CaseNotOpen"] * (n - 1) + ["ok"]
    assert svc.store.count("reviews") == 1


def test_default_app_reads_token_from_environment(tmp_path, monkeypatch):
    from services.moderation import app as app_module

    monkeypatch.setattr(app_module, "build_service", lambda: make(tmp_path, FakeScorer()))
    name = load_config("service")["auth"]["token_env"]
    monkeypatch.delenv(name, raising=False)
    assert TestClient(app_module.create_default_app()).get("/queue", headers=AUTH).status_code == 503
    monkeypatch.setenv(name, TOKEN)
    assert TestClient(app_module.create_default_app()).get("/queue", headers=AUTH).status_code == 200
