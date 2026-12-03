"""Slice 4.7: strike và kháng nghị bản tối thiểu. Strike chỉ đến từ quyết định của CON NGƯỜI. Dữ liệu giả cho test."""
import secrets

import pytest

from src.common.config import load_config
from src.moderation.policy import load_policy
from services.moderation.service import InvalidContent
from services.moderation.store import AppealNotAllowed, Store
from tests.test_service_core import FakeScorer, make

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402
from services.moderation.app import create_app  # noqa: E402

TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}
S = load_policy()["strikes"]
DAY = 86400


class Clock:
    t = 1_000_000.0

    def __call__(self):
        return self.t


def build(tmp_path):
    clock = Clock()
    svc = make(tmp_path, FakeScorer(0.97), store=Store(tmp_path / "m.sqlite3", clock=clock))
    return svc, clock, TestClient(create_app(svc, TOKEN))


def removed(svc, i, author="u1", action="REMOVE", label="OFFENSIVE"):
    cid = svc.moderate(f"c{i}", f"nội dung số {i}", author_id=author)["case_id"]
    svc.review(cid, action, label, "lý do", "mod")
    return cid


# --- strike ---------------------------------------------------------------------

def test_strikes_come_only_from_moderator_removals(tmp_path):
    svc, *_ = build(tmp_path)
    svc.moderate("máy", "chỉ máy quyết định", author_id="u1")
    removed(svc, 1, action="DEMOTE")
    removed(svc, 2, action="ALLOW", label="CLEAN")
    removed(svc, 3, author=None)
    assert svc.author_standing("u1") == {"author_id": "u1", "active_strikes": 0, "status": "none"}
    removed(svc, 4)
    assert svc.author_standing("u1")["active_strikes"] == 1


@pytest.mark.parametrize("n,status", [
    (0, "none"), (S["warn_at"], "warning"), (S["restrict_posting_at"], "restrict_posting"),
    (S["temp_ban_at"], "temp_ban"), (S["temp_ban_at"] + 2, "temp_ban"),
])
def test_status_follows_policy_thresholds(tmp_path, n, status):
    svc, *_ = build(tmp_path)
    for i in range(n):
        removed(svc, i)
    assert svc.author_standing("u1")["status"] == status


def test_strikes_expire(tmp_path):
    svc, clock, _ = build(tmp_path)
    removed(svc, 1)
    clock.t += S["expire_days"] * DAY - 1
    assert svc.author_standing("u1")["active_strikes"] == 1
    clock.t += 2
    assert svc.author_standing("u1")["active_strikes"] == 0


# --- kháng nghị -------------------------------------------------------------------

def test_overturned_appeal_voids_the_strike_and_the_removal(tmp_path):
    svc, *_ = build(tmp_path)
    cid = removed(svc, 1)
    appeal = svc.appeal(cid, "tôi bị gỡ nhầm")
    assert [a["id"] for a in svc.open_appeals()] == [appeal["id"]]
    assert svc.moderate("c1", "nội dung số 1", author_id="u1")["final_action"] == "REMOVE"
    svc.resolve_appeal(appeal["id"], "overturned", "mod2", "đúng là nhầm")
    assert svc.author_standing("u1")["active_strikes"] == 0 and svc.open_appeals() == []
    replay = svc.moderate("c1", "nội dung số 1", author_id="u1")
    assert replay["final_action"] == "ALLOW" and replay["review"]["action"] == "REMOVE"


def test_upheld_appeal_changes_nothing(tmp_path):
    svc, *_ = build(tmp_path)
    cid = removed(svc, 1)
    svc.resolve_appeal(svc.appeal(cid, "xin xem lại")["id"], "upheld", "mod2", "giữ nguyên")
    assert svc.author_standing("u1")["active_strikes"] == 1
    assert svc.moderate("c1", "nội dung số 1")["final_action"] == "REMOVE"


@pytest.mark.parametrize("case", ["open", "allowed", "twice", "missing"])
def test_appeals_only_once_and_only_against_a_moderator_restriction(tmp_path, case):
    svc, *_ = build(tmp_path)
    if case == "open":
        cid = svc.moderate("c", "đang chờ")["case_id"]
    elif case == "allowed":
        cid = removed(svc, 1, action="ALLOW", label="CLEAN")
    elif case == "twice":
        cid = removed(svc, 1)
        svc.appeal(cid, "lần một")
    else:
        cid = 999
    with pytest.raises((AppealNotAllowed, LookupError)):
        svc.appeal(cid, "lý do")


def test_appeal_resolution_is_single_and_validated(tmp_path):
    svc, *_ = build(tmp_path)
    appeal = svc.appeal(removed(svc, 1), "xin xem lại")["id"]
    for bad in (("maybe", "m", "r"), ("upheld", "", "r"), ("upheld", "m", "  ")):
        with pytest.raises(InvalidContent):
            svc.resolve_appeal(appeal, *bad)
    svc.resolve_appeal(appeal, "upheld", "m", "r")
    with pytest.raises(AppealNotAllowed):
        svc.resolve_appeal(appeal, "overturned", "m", "r")
    assert svc.author_standing("u1")["active_strikes"] == 1


def test_overturned_reviews_never_become_training_feedback(tmp_path):
    svc, *_ = build(tmp_path)
    a, b = removed(svc, 1), removed(svc, 2)
    svc.resolve_appeal(svc.appeal(a, "nhầm")["id"], "overturned", "m", "r")
    assert [i["case_id"] for i in svc.export_labels(0, 100)["items"]] == [b]


@pytest.mark.parametrize("author", ["", "a" * 201, 5, "a\ud800"])
def test_bad_author_id_rejected(tmp_path, author):
    svc, *_ = build(tmp_path)
    with pytest.raises(InvalidContent):
        svc.moderate("c", "chào", author_id=author)
    assert svc.store.count("moderation_cases") == 0


# --- HTTP ---------------------------------------------------------------------------

def test_http_flow_and_auth(tmp_path):
    svc, _, client = build(tmp_path)
    r = client.post("/moderate", json={"content_id": "c1", "text": "nội dung", "author_id": "u9"})
    cid = r.json()["case_id"]
    client.post(f"/cases/{cid}/review", headers=AUTH,
                json={"action": "REMOVE", "label": "OFFENSIVE", "reason": "r", "moderator_id": "m"})
    # kháng nghị đi qua backend như /moderate (không cần token moderator)
    appeal = client.post(f"/cases/{cid}/appeal", json={"reason": "nhầm"})
    assert appeal.status_code == 201 and appeal.json()["status"] == "open"
    assert client.post(f"/cases/{cid}/appeal", json={"reason": "nữa"}).status_code == 409
    assert client.post("/cases/999/appeal", json={"reason": "x"}).status_code == 404
    for url in ("/appeals", "/authors/u9/strikes"):
        assert client.get(url).status_code == 401
    assert client.get("/authors/u9/strikes", headers=AUTH).json()["active_strikes"] == 1
    [item] = client.get("/appeals", headers=AUTH).json()["items"]
    body = {"outcome": "overturned", "moderator_id": "m2", "reason": "ok"}
    assert client.post(f"/appeals/{item['id']}/resolve", json=body).status_code == 401
    assert client.post(f"/appeals/{item['id']}/resolve", json=body, headers=AUTH).status_code == 200
    assert client.get("/authors/u9/strikes", headers=AUTH).json()["status"] == "none"
    assert client.post("/events", json={"content_id": "e", "text": "chào", "author_id": "u9"}).status_code == 202


def test_strike_tables_are_append_only_where_it_matters(tmp_path):
    import sqlite3

    svc, *_ = build(tmp_path)
    removed(svc, 1)
    con = sqlite3.connect(tmp_path / "m.sqlite3")
    try:
        with pytest.raises(sqlite3.DatabaseError):
            con.execute("DELETE FROM strikes")
    finally:
        con.close()


def test_length_limit_is_configured():
    assert load_config("service")["limits"]["max_author_id_chars"] == 200
