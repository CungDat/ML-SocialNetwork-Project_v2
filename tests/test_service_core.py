"""Slice 3.1: ModerationService + store SQLite (idempotency, fallback rule-only, trần hành động khi ngưỡng placeholder).

Mọi văn bản và từ điển ở đây là dữ liệu giả cho test, không dùng cho số liệu.
"""
import copy
import hashlib
import json
import sqlite3
import threading

import pytest

from src.common.config import load_config
from src.moderation.decision import DecisionEngine
from src.moderation.policy import load_policy
from src.moderation.rules import RuleSet
from services.moderation.service import (
    IdempotencyConflict, InvalidContent, ModerationService, validate_service_config,
)
from services.moderation.store import Store, StoreError

RULES = {
    "rules": [
        {"id": "h1", "label": "HATE", "pattern": "xyzzy"},
        {"id": "o1", "label": "OFFENSIVE", "pattern": "plugh"},
    ],
    "whitelist": [],
}


class FakeScorer:
    model_version = "fake_v1"
    model_sha256 = "a" * 64
    temperature = 1.0

    def __init__(self, p=0.1):
        self.p, self.calls = p, 0

    def score(self, text):
        self.calls += 1
        if isinstance(self.p, Exception):
            raise self.p
        return self.p


def thresholds(status="placeholder"):
    th = copy.deepcopy(load_config("thresholds"))
    th.update(status=status, default={"low": 0.5, "high": 0.9},
              per_label={"OFFENSIVE": {"low": 0.5, "high": 0.9}, "HATE": {"low": 0.4, "high": 0.95}},
              tightened_for_new_accounts={"delta_high": -0.05})
    return th


def make(tmp_path, scorer, status="placeholder", cfg=None, store=None):
    policy = load_policy()
    return ModerationService(
        engine=DecisionEngine(policy, thresholds(status)),
        ruleset=RuleSet.from_config(RULES, policy),
        ruleset_text="rules-for-test",
        scorer=scorer,
        store=store or Store(tmp_path / "m.sqlite3", clock=lambda: 1000.0),
        cfg=cfg or load_config("service"),
    )


# --- đường bình thường -------------------------------------------------------

@pytest.mark.parametrize("p,text,action,label,queued", [
    (0.05, "chào bạn", "ALLOW", "CLEAN", False),
    (0.70, "chào bạn", "DEMOTE", "OFFENSIVE", False),
    (0.97, "chào bạn", "REVIEW", "OFFENSIVE", True),
    (0.10, "đồ xyzzy", "DEMOTE", "HATE", False),
    (0.50, "đồ xyzzy", "REVIEW", "HATE", True),
])
def test_normal_path_follows_decision_engine(tmp_path, p, text, action, label, queued):
    svc = make(tmp_path, FakeScorer(p))
    r = svc.moderate("c1", text)
    assert (r["action"], r["label"], r["queued"]) == (action, label, queued)
    assert r["degraded"] is False and r["replayed"] is False and r["p_toxic"] == p
    assert r["trace"]["model_version"] == "fake_v1"
    case = svc.store.get_case(r["case_id"])
    assert case["status"] == ("open" if queued else "closed")
    assert case["text"] == text and len(case["decisions"]) == 1
    assert case["decisions"][0]["model_version_id"] is not None
    assert svc.store.list_jobs() == []


def test_new_account_flag_reaches_engine(tmp_path):
    svc = make(tmp_path, FakeScorer(0.86))
    assert svc.moderate("a", "chào")["action"] == "DEMOTE"
    assert svc.moderate("b", "chào", is_new_account=True)["action"] == "REVIEW"


# --- trần hành động khi ngưỡng chưa chọn trên gold -----------------------------

def test_placeholder_thresholds_cap_remove_to_review_and_say_so(tmp_path):
    r = make(tmp_path, FakeScorer(0.99)).moderate("c1", "đồ xyzzy")
    assert r["action"] == "REVIEW" and r["queued"] is True
    assert r["trace"]["original_action"] == "REMOVE"
    assert r["trace"]["override_reason"] == "thresholds_not_from_gold"
    assert r["trace"]["thresholds_status"] == "placeholder"


def auto_remove_cfg(allowed):
    cfg = copy.deepcopy(load_config("service"))
    cfg["placeholder_cap"]["allow_auto_remove"] = allowed
    return cfg


@pytest.mark.parametrize("new_account", [False, True])
def test_auto_remove_switch_keeps_review_even_with_gold_thresholds(tmp_path, new_account):
    svc = make(tmp_path, FakeScorer(1.0), status="chosen_on_gold", cfg=auto_remove_cfg(False))
    r = svc.moderate("c1", "đồ xyzzy", is_new_account=new_account)
    assert r["action"] == "REVIEW" and r["queued"] is True
    assert r["trace"]["original_action"] == "REMOVE" and r["trace"]["override_reason"] == "auto_remove_disabled"


def test_shipped_config_does_not_remove_automatically():
    assert load_config("service")["placeholder_cap"]["allow_auto_remove"] is False


def test_chosen_thresholds_allow_remove(tmp_path):
    svc = make(tmp_path, FakeScorer(0.99), status="chosen_on_gold", cfg=auto_remove_cfg(True))
    r = svc.moderate("c1", "đồ xyzzy")
    assert r["action"] == "REMOVE" and r["queued"] is True and "original_action" not in r["trace"]


# --- fallback rule-only ------------------------------------------------------

@pytest.mark.parametrize("text,action,label,queued", [
    ("đồ xyzzy", "REVIEW", "HATE", True),
    ("đồ plugh", "LABEL", "OFFENSIVE", False),
    ("xyzzy và plugh", "REVIEW", "HATE", True),
    ("chào bạn", "ALLOW", "CLEAN", False),
])
@pytest.mark.parametrize("new_account", [False, True])
def test_fallback_table(tmp_path, text, action, label, queued, new_account):
    svc = make(tmp_path, FakeScorer(RuntimeError("boom")), status="chosen_on_gold")
    r = svc.moderate("c1", text, is_new_account=new_account)
    assert (r["action"], r["label"], r["queued"]) == (action, label, queued)
    assert r["degraded"] is True and r["p_toxic"] is None and r["zone"] is None
    assert r["trace"]["label_source"] == "rule_fallback"
    assert r["trace"]["fallback_reason"] == "scorer_error"
    assert [j["kind"] for j in svc.store.list_jobs()] == ["rescore"]
    assert svc.store.list_jobs()[0]["status"] == "pending"
    assert svc.store.get_case(r["case_id"])["decisions"][0]["model_version_id"] is None


def test_missing_scorer_is_degraded(tmp_path):
    r = make(tmp_path, None).moderate("c1", "chào")
    assert r["degraded"] and r["trace"]["fallback_reason"] == "scorer_unavailable"


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.5, None, "0.5", True])
def test_invalid_scorer_output_is_not_trusted(tmp_path, bad):
    r = make(tmp_path, FakeScorer(bad)).moderate("c1", "chào")
    assert r["degraded"] and r["trace"]["fallback_reason"] == "scorer_invalid_output"


def test_hanging_scorer_times_out_and_busy_slots_degrade_immediately(tmp_path):
    release = threading.Event()

    class Hang(FakeScorer):
        def score(self, text):
            release.wait(10)
            return 0.1

    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"].update(timeout_s=0.05, max_inflight=1)
    svc = make(tmp_path, Hang(), cfg=cfg)
    try:
        assert svc.moderate("c1", "chào")["trace"]["fallback_reason"] == "scorer_timeout"
        assert svc.moderate("c2", "chào")["trace"]["fallback_reason"] == "scorer_busy"
    finally:
        release.set()


@pytest.mark.parametrize("mutate", [
    lambda c: c["fallback"]["by_rule_label"]["HATE"].update(action="REMOVE"),
    lambda c: c["fallback"]["no_hit"].update(action="REMOVE"),
    lambda c: c["fallback"]["no_hit"].update(action="NOPE"),
    lambda c: c["fallback"]["by_rule_label"].pop("OFFENSIVE"),
    lambda c: c.update(queue_actions=["REMOVE"]),
    lambda c: c["placeholder_cap"].update(to="REMOVE"),
    lambda c: c["scorer"].update(timeout_s=0),
    lambda c: c["scorer"].update(max_inflight=0),
])
def test_unsafe_service_config_is_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


def test_shipped_service_config_is_valid():
    validate_service_config(load_config("service"), load_policy())


# --- idempotency ---------------------------------------------------------------

def test_repeat_returns_stored_decision_without_rescoring(tmp_path):
    scorer = FakeScorer(0.97)
    svc = make(tmp_path, scorer)
    first = svc.moderate("c1", "chào")
    scorer.p = 0.01
    again = svc.moderate("c1", "chào")
    assert again["replayed"] is True and scorer.calls == 1
    for k in ("case_id", "action", "label", "zone", "p_toxic", "degraded", "queued", "trace"):
        assert again[k] == first[k]
    assert svc.store.count("moderation_cases") == 1 and svc.store.count("decisions") == 1


def test_same_key_different_text_conflicts(tmp_path):
    svc = make(tmp_path, FakeScorer())
    svc.moderate("c1", "chào")
    with pytest.raises(IdempotencyConflict):
        svc.moderate("c1", "chào ")
    assert svc.store.count("decisions") == 1


def test_new_version_is_a_new_case(tmp_path):
    svc = make(tmp_path, FakeScorer())
    a, b = svc.moderate("c1", "chào"), svc.moderate("c1", "tạm biệt", content_version=2)
    assert a["case_id"] != b["case_id"]


def test_idempotency_survives_restart(tmp_path):
    first = make(tmp_path, FakeScorer(0.97)).moderate("c1", "chào")
    again = make(tmp_path, FakeScorer(0.01)).moderate("c1", "chào")
    assert again["replayed"] and again["case_id"] == first["case_id"] and again["action"] == "REVIEW"


@pytest.mark.parametrize("p", [0.97, None])
def test_concurrent_duplicates_create_one_case_and_one_decision(tmp_path, p):
    n = 4
    barrier = threading.Barrier(n)

    class Race(FakeScorer):
        def score(self, text):
            barrier.wait(10)  # mọi luồng đã qua bước tra cứu trước khi luồng nào ghi
            if p is None:
                raise RuntimeError("down")
            return p

    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"].update(timeout_s=10, max_inflight=n)
    svc = make(tmp_path, Race(), cfg=cfg)
    out, errors = [], []

    def go():
        try:
            out.append(svc.moderate("c1", "chào"))
        except Exception as e:  # pragma: no cover - chỉ để báo lỗi từ luồng
            errors.append(e)

    ts = [threading.Thread(target=go) for _ in range(n)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert not errors and len(out) == n
    assert len({r["case_id"] for r in out}) == 1 and sum(not r["replayed"] for r in out) == 1
    assert svc.store.count("moderation_cases") == 1 and svc.store.count("decisions") == 1
    assert svc.store.count("jobs") == (1 if p is None else 0)


# --- đầu vào -------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(content_id="c", text=""), dict(content_id="c", text="   \n"), dict(content_id="c", text=None),
    dict(content_id="c", text="a" * 2001), dict(content_id="", text="a"), dict(content_id=5, text="a"),
    dict(content_id="x" * 201, text="a"), dict(content_id="c", text="a", content_version=0),
    dict(content_id="c", text="a", content_version=True), dict(content_id="c", text="a", is_new_account="no"),
    dict(content_id="c", text="a\ud800"), dict(content_id="c\ud800", text="a"),
])
def test_invalid_input_rejected_and_nothing_stored(tmp_path, kwargs):
    scorer = FakeScorer()
    svc = make(tmp_path, scorer)
    with pytest.raises(InvalidContent):
        svc.moderate(**kwargs)
    assert svc.store.count("moderation_cases") == 0 and scorer.calls == 0


def test_emoji_only_text_is_accepted(tmp_path):
    assert make(tmp_path, FakeScorer()).moderate("c", "🖕")["action"] == "ALLOW"


# --- lưu trữ -------------------------------------------------------------------

def test_versions_of_model_and_ruleset_are_recorded_once(tmp_path):
    for _ in range(2):
        svc = make(tmp_path, FakeScorer())
        r = svc.moderate("c1", "chào")
    assert svc.store.count("model_versions") == 1 and svc.store.count("rulesets") == 1
    d = svc.store.get_case(r["case_id"])["decisions"][0]
    assert d["ruleset_sha256"] == hashlib.sha256(b"rules-for-test").hexdigest()


def test_decisions_are_append_only(tmp_path):
    svc = make(tmp_path, FakeScorer())
    svc.moderate("c1", "chào")
    con = sqlite3.connect(tmp_path / "m.sqlite3")
    try:
        for sql in ("UPDATE decisions SET action='REMOVE'", "DELETE FROM decisions"):
            with pytest.raises(sqlite3.DatabaseError):
                con.execute(sql)
    finally:
        con.close()


def test_failed_write_is_atomic_and_raises_store_error(tmp_path):
    svc = make(tmp_path, FakeScorer(RuntimeError("down")))
    con = sqlite3.connect(tmp_path / "m.sqlite3")
    con.execute("CREATE TRIGGER block_jobs BEFORE INSERT ON jobs BEGIN SELECT RAISE(ABORT, 'no'); END")
    con.commit()
    con.close()
    with pytest.raises(StoreError):
        svc.moderate("c1", "chào")
    assert svc.store.count("moderation_cases") == 0 and svc.store.count("decisions") == 0


def test_trace_is_json_and_reproduces_config(tmp_path):
    r = make(tmp_path, FakeScorer(0.7)).moderate("c1", "đồ plugh")
    json.dumps(r["trace"])
    for k in ("config_hash", "service_config_hash", "ruleset_sha256", "rule_ids", "rule_hits", "thresholds_used"):
        assert k in r["trace"], k
