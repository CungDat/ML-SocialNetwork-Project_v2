"""Slice 3.4: circuit breaker, job (lease, retry, dead-letter), chấm lại, /events. Đồng hồ giả, không sleep."""
import copy
import secrets
import sqlite3
import threading

import pytest

from src.common.config import load_config
from src.moderation.policy import load_policy
from services.moderation.breaker import CircuitBreaker
from services.moderation.service import IdempotencyConflict, validate_service_config
from services.moderation.store import Store, StoreError
from services.moderation.worker import Worker
from tests.test_service_core import FakeScorer, make

CFG = load_config("service")
W, B = CFG["worker"], CFG["breaker"]


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def build(tmp_path, p=0.1, status="placeholder", cfg=None):
    clock = Clock()
    scorer = None if p == "none" else FakeScorer(p)
    svc = make(tmp_path, scorer, status=status, cfg=cfg, store=Store(tmp_path / "m.sqlite3", clock=clock))
    svc.breaker.clock = clock
    return svc, scorer, clock, Worker(svc)


def drain(worker, limit=100):
    n = 0
    while worker.run_once():
        n += 1
        assert n < limit, "worker không dừng"
    return n


def job(svc, kind="rescore"):
    [j] = [j for j in svc.store.list_jobs() if j["kind"] == kind]
    return j


# --- breaker -------------------------------------------------------------------

def test_breaker_opens_after_consecutive_failures_then_probes_once():
    clock = Clock()
    b = CircuitBreaker(failure_threshold=3, open_s=10, clock=clock)
    for _ in range(2):
        assert b.allow()
        b.failure()
    b.success()  # thành công xóa chuỗi lỗi
    for _ in range(3):
        assert b.allow() and b.state == "closed"
        b.failure()
    assert b.state == "open" and not b.allow()
    clock.t += 9.9
    assert not b.allow()
    clock.t += 0.2
    assert b.allow() and b.state == "half_open"
    assert not b.allow(), "half-open chỉ cho một lệnh thử"
    b.failure()
    assert b.state == "open" and not b.allow()
    clock.t += 10.1
    assert b.allow()
    b.success()
    assert b.state == "closed" and b.allow() and b.allow()


def test_cancelled_probe_does_not_wedge_the_breaker():
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, open_s=10, clock=clock)
    b.allow()
    b.failure()
    clock.t += 11
    assert b.allow()
    b.cancel()
    assert b.allow()


def test_service_stops_calling_a_failing_scorer(tmp_path):
    svc, scorer, clock, _ = build(tmp_path, RuntimeError("down"))
    n = B["failure_threshold"]
    reasons = [svc.moderate(f"c{i}", "chào")["trace"]["fallback_reason"] for i in range(n + 3)]
    assert reasons == ["scorer_error"] * n + ["breaker_open"] * 3 and scorer.calls == n
    assert svc.health()["breaker"] == "open" and svc.health()["model"] == "degraded"
    clock.t += B["open_s"] + 1
    scorer.p = 0.1
    assert svc.moderate("after", "chào")["degraded"] is False
    assert svc.health()["breaker"] == "closed" and svc.health()["model"] == "ok"


# --- chấm lại ------------------------------------------------------------------

def test_rescore_appends_a_decision_once_the_model_is_back(tmp_path):
    svc, scorer, clock, worker = build(tmp_path, RuntimeError("down"))
    cid = svc.moderate("c1", "chào")["case_id"]
    scorer.p = 0.97
    assert drain(worker) == 1
    case = svc.store.get_case(cid)
    assert [d["degraded"] for d in case["decisions"]] == [True, False]
    assert case["decisions"][-1]["action"] == "REVIEW" and case["status"] == "open"
    assert job(svc)["status"] == "done"
    assert svc.moderate("c1", "chào")["final_action"] == "REVIEW"


def test_rescore_can_release_a_case_from_the_queue(tmp_path):
    svc, scorer, _, worker = build(tmp_path, RuntimeError("down"))
    r = svc.moderate("c1", "đồ xyzzy")
    assert r["queued"]
    scorer.p = 0.1
    drain(worker)
    assert svc.queue()["total"] == 0 and svc.store.get_case(r["case_id"])["status"] == "closed"


def test_rescore_keeps_new_account_flag(tmp_path):
    svc, scorer, _, worker = build(tmp_path, RuntimeError("down"))
    cid = svc.moderate("c1", "chào", is_new_account=True)["case_id"]
    scorer.p = 0.86
    drain(worker)
    assert svc.store.get_case(cid)["decisions"][-1]["action"] == "REVIEW"


def test_rescore_never_overrides_a_moderator(tmp_path):
    svc, scorer, _, worker = build(tmp_path, RuntimeError("down"))
    cid = svc.moderate("c1", "đồ xyzzy")["case_id"]
    svc.review(cid, "ALLOW", "CLEAN", "ổn", "mod")
    scorer.p = 0.99
    drain(worker)
    case = svc.store.get_case(cid)
    assert len(case["decisions"]) == 1 and case["status"] == "resolved" and job(svc)["status"] == "done"


def test_review_arriving_while_rescoring_wins(tmp_path):
    svc, scorer, _, worker = build(tmp_path, RuntimeError("down"))
    cid = svc.moderate("c1", "đồ xyzzy")["case_id"]

    def score(_text):
        svc.review(cid, "ALLOW", "CLEAN", "ổn", "mod")
        return 0.99

    scorer.score = score
    drain(worker)
    case = svc.store.get_case(cid)
    assert len(case["decisions"]) == 1 and case["status"] == "resolved" and job(svc)["status"] == "done"


def test_failed_rescore_backs_off_exponentially_then_dies(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["breaker"]["failure_threshold"] = 1000
    svc, _, clock, worker = build(tmp_path, RuntimeError("secret text"), cfg=cfg)
    cid = svc.moderate("c1", "chào")["case_id"]
    delays = []
    for attempt in range(1, W["max_attempts"] + 1):
        assert worker.run_once()
        j = job(svc)
        assert j["attempts"] == attempt and j["last_error"] == "scorer_error"
        if attempt < W["max_attempts"]:
            assert j["status"] == "pending"
            delays.append(j["next_attempt_at"] - clock.t)
            assert not worker.run_once(), "chưa tới hạn thử lại"
            clock.t = j["next_attempt_at"]
    assert delays == [min(W["backoff_base_s"] * 2**i, W["backoff_max_s"]) for i in range(len(delays))]
    assert job(svc)["status"] == "dead" and not worker.run_once()
    assert svc.health()["jobs"] == {"pending": 0, "dead": 1}
    assert len(svc.store.get_case(cid)["decisions"]) == 1


@pytest.mark.parametrize("p", ["none", RuntimeError("down")])
def test_outage_does_not_burn_attempts_while_model_cannot_be_called(tmp_path, p):
    svc, _, clock, worker = build(tmp_path, p)
    svc.moderate("c1", "chào")
    if p != "none":
        for _ in range(B["failure_threshold"]):
            svc.breaker.failure()
        svc.breaker.open_s = 10**9
    for _ in range(W["max_attempts"] * 3):
        assert worker.run_once()
        assert not worker.run_once()
        clock.t += W["defer_s"]
    j = job(svc)
    assert j["status"] == "pending" and j["attempts"] == 0


# --- lease ---------------------------------------------------------------------

def test_expired_lease_is_reclaimed_and_stale_owner_is_ignored(tmp_path):
    svc, scorer, clock, worker = build(tmp_path, RuntimeError("down"))
    svc.moderate("c1", "chào")
    stale = svc.store.claim_job(W["lease_s"], W["max_attempts"])
    assert stale and svc.store.claim_job(W["lease_s"], W["max_attempts"]) is None
    clock.t += W["lease_s"] + 1
    fresh = svc.store.claim_job(W["lease_s"], W["max_attempts"])
    assert fresh["id"] == stale["id"] and fresh["attempts"] == 2
    svc.store.retry_job(stale, "muộn", next_attempt_at=0, dead=True)
    svc.store.finish_job(stale)
    assert job(svc)["status"] == "processing" and job(svc)["last_error"] != "muộn"
    svc.store.finish_job(fresh)
    assert job(svc)["status"] == "done"


def test_job_that_keeps_killing_the_worker_ends_up_dead(tmp_path):
    svc, _, clock, _ = build(tmp_path, RuntimeError("down"))
    svc.moderate("c1", "chào")
    for _ in range(W["max_attempts"]):
        assert svc.store.claim_job(W["lease_s"], W["max_attempts"])  # chết giữa chừng, không báo gì
        clock.t += W["lease_s"] + 1
    assert svc.store.claim_job(W["lease_s"], W["max_attempts"]) is None
    assert job(svc)["status"] == "dead" and job(svc)["last_error"] == "lease_expired"


def test_two_workers_never_claim_the_same_job(tmp_path):
    svc, *_ = build(tmp_path, RuntimeError("down"))
    for i in range(4):
        svc.moderate(f"c{i}", "chào")
    n, got = 8, []
    barrier = threading.Barrier(n)

    def go():
        barrier.wait(10)
        j = svc.store.claim_job(W["lease_s"], W["max_attempts"])
        if j:
            got.append(j["id"])

    ts = [threading.Thread(target=go) for _ in range(n)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert sorted(got) == sorted(set(got)) and len(got) == 4


def test_unexpected_error_in_a_job_is_recorded_without_text(tmp_path, monkeypatch):
    svc, _, _, worker = build(tmp_path)
    svc.enqueue("c1", "nội dung bí mật")
    monkeypatch.setattr(svc.ruleset, "match", lambda t: (_ for _ in ()).throw(KeyError(t)))
    assert worker.run_once()
    j = job(svc, "moderate")
    assert j["status"] == "pending" and j["last_error"] == "KeyError"


# --- events --------------------------------------------------------------------

def test_enqueue_then_worker_decides(tmp_path):
    svc, scorer, _, worker = build(tmp_path, 0.97)
    r = svc.enqueue("c1", "chào", is_new_account=True)
    assert r == {"case_id": r["case_id"], "status": "pending", "replayed": False, "final_action": None}
    assert scorer.calls == 0 and svc.queue()["total"] == 0
    assert drain(worker) == 1
    again = svc.enqueue("c1", "chào")
    assert again == {"case_id": r["case_id"], "status": "open", "replayed": True, "final_action": "REVIEW"}
    case = svc.store.get_case(r["case_id"])
    assert len(case["decisions"]) == 1 and case["decisions"][0]["trace"]["is_new_account"] is True


def test_enqueued_content_with_model_down_gets_fallback_then_rescore(tmp_path):
    svc, scorer, _, worker = build(tmp_path, RuntimeError("down"))
    cid = svc.enqueue("c1", "đồ xyzzy")["case_id"]
    assert worker.run_once()
    assert svc.store.get_case(cid)["decisions"][-1]["degraded"]
    scorer.p = 0.1
    drain(worker)
    assert [d["degraded"] for d in svc.store.get_case(cid)["decisions"]] == [True, False]


def test_sync_moderate_on_a_pending_case_decides_it_once(tmp_path):
    svc, scorer, _, worker = build(tmp_path, 0.97)
    cid = svc.enqueue("c1", "chào")["case_id"]
    r = svc.moderate("c1", "chào")
    assert r["case_id"] == cid and r["action"] == "REVIEW" and r["replayed"] is False
    assert job(svc, "moderate")["status"] == "done" and drain(worker) == 0
    assert len(svc.store.get_case(cid)["decisions"]) == 1 and scorer.calls == 1


def test_enqueue_conflicts_and_validates_like_moderate(tmp_path):
    svc, *_ = build(tmp_path)
    svc.enqueue("c1", "chào")
    with pytest.raises(IdempotencyConflict):
        svc.enqueue("c1", "khác")
    with pytest.raises(IdempotencyConflict):
        svc.moderate("c1", "khác")
    assert svc.store.count("jobs") == 1 and svc.store.count("decisions") == 0


# --- HTTP + vòng lặp -------------------------------------------------------------

def test_events_endpoint_and_background_worker(tmp_path):
    pytest.importorskip("fastapi", reason="cần requirements-service.txt")
    from fastapi.testclient import TestClient
    from services.moderation.app import create_app

    done = threading.Event()
    svc = make(tmp_path, FakeScorer(0.97))
    original = svc.store.complete_case

    def complete(*a, **k):
        out = original(*a, **k)
        done.set()
        return out

    svc.store.complete_case = complete
    with TestClient(create_app(svc, secrets.token_hex(16), run_worker=True)) as client:
        r = client.post("/events", json={"content_id": "e1", "text": "chào"})
        assert r.status_code == 202 and r.json()["status"] == "pending"
        assert done.wait(10), "worker nền không xử lý job"
        again = client.post("/events", json={"content_id": "e1", "text": "chào"})
        assert again.status_code == 202 and again.json()["final_action"] == "REVIEW"
        assert client.post("/events", json={"content_id": "e1", "text": "khác"}).status_code == 409
        assert client.post("/events", json={"content_id": "e2"}).status_code == 422
    assert not [t for t in threading.enumerate() if t.name == "moderation-worker" and t.is_alive()]


def test_run_forever_survives_store_errors(tmp_path):
    svc, *_ = build(tmp_path)
    worker = Worker(svc)
    stop, calls = threading.Event(), []

    def claim(*_a):
        calls.append(1)
        if len(calls) >= 3:
            stop.set()
        raise StoreError("db bận")

    svc.store.claim_job = claim
    worker.poll_s = 0.01
    worker.run_forever(stop)
    assert len(calls) >= 3


# --- cấu hình + schema -----------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda c: c["breaker"].update(failure_threshold=0),
    lambda c: c["breaker"].update(open_s=0),
    lambda c: c["worker"].update(max_attempts=0),
    lambda c: c["worker"].update(lease_s=c["scorer"]["timeout_s"]),
    lambda c: c["worker"].update(poll_s=0),
    lambda c: c["worker"].update(backoff_max_s=0),
    lambda c: c["worker"].update(defer_s=0),
])
def test_unsafe_worker_config_rejected(mutate):
    cfg = copy.deepcopy(CFG)
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


def test_database_from_an_older_schema_is_refused(tmp_path):
    con = sqlite3.connect(tmp_path / "old.sqlite3")
    con.execute("CREATE TABLE moderation_cases (id INTEGER PRIMARY KEY)")
    con.commit()
    con.close()
    with pytest.raises(StoreError, match="schema"):
        Store(tmp_path / "old.sqlite3")
    Store(tmp_path / "new.sqlite3")
    Store(tmp_path / "new.sqlite3")  # mở lại DB cùng phiên bản
