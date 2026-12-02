"""Slice 4.6: đưa lại job dead, client của giao diện duyệt, và app Streamlit (AppTest, không cần trình duyệt).

Văn bản ở đây là dữ liệu giả cho test.
"""
import secrets

import pytest

from src.common.config import ROOT, load_config
from tests.test_service_core import FakeScorer, make

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402
from services.moderation.app import create_app  # noqa: E402
from services.moderation.worker import Worker  # noqa: E402
from services.moderation_ui import client as ui_client  # noqa: E402

TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}
HOSTILE = "![x](http://evil.example/pix.png) **đậm** <img src=http://evil.example/a> xem [đây](http://evil.example)"
APP = str(ROOT / "services" / "moderation_ui" / "app.py")


def service(tmp_path, scorer=None):
    svc = make(tmp_path, scorer or FakeScorer(0.97))
    return svc, TestClient(create_app(svc, TOKEN))


def dead_job(svc):
    worker = Worker(svc)
    clock = [1000.0]
    svc.store.clock = lambda: clock[0]
    svc.breaker.failure_threshold = 10**9
    svc.moderate("c1", "chào")
    for _ in range(svc.cfg["worker"]["max_attempts"]):
        assert worker.run_once()
        clock[0] += 10**4
    assert svc.store.job_counts()["dead"] == 1
    return worker


# --- requeue -------------------------------------------------------------------

def test_requeue_brings_dead_jobs_back_and_the_worker_finishes_them(tmp_path):
    scorer = FakeScorer(RuntimeError("down"))
    svc, client = service(tmp_path, scorer)
    worker = dead_job(svc)
    scorer.p = 0.97
    r = client.post("/jobs/requeue", headers=AUTH)
    assert r.status_code == 200 and r.json() == {"requeued": 1}
    assert svc.store.job_counts() == {"pending": 1, "dead": 0}
    assert worker.run_once() and svc.store.list_jobs()[0]["status"] == "done"
    assert client.post("/jobs/requeue", headers=AUTH).json() == {"requeued": 0}


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer sai"}])
def test_requeue_needs_the_token(tmp_path, headers):
    svc, client = service(tmp_path, FakeScorer(RuntimeError("down")))
    dead_job(svc)
    assert client.post("/jobs/requeue", headers=headers).status_code == 401
    assert svc.store.job_counts()["dead"] == 1


# --- client ------------------------------------------------------------------------

def test_client_covers_the_moderator_flow(tmp_path):
    svc, http = service(tmp_path)
    cid = svc.moderate("c1", "nội dung chờ duyệt")["case_id"]
    c = ui_client.ModeratorClient(http, TOKEN)
    assert c.health()["model"] == "ok"
    q = c.queue(limit=10, offset=0)
    assert q["total"] == 1 and q["items"][0]["case_id"] == cid
    assert c.case(cid)["decisions"]
    assert c.review(cid, "REMOVE", "OFFENSIVE", "lý do", "mod_an")["status"] == "resolved"
    series = c.metrics()
    assert ("moderation_queue_length", "", 0) in series
    assert any(n == "moderation_decisions_total" and 'action="REVIEW"' in labels and v == 1
               for n, labels, v in series)
    assert c.requeue() == 0


@pytest.mark.parametrize("call,match", [
    (lambda c: c.case(999), "không có"),
    (lambda c: c.review(1, "ALLOW", "CLEAN", "", "m"), "reason"),
    (lambda c: c.review(2, "ALLOW", "CLEAN", "ok", "m"), "đã"),
])
def test_client_turns_api_errors_into_messages(tmp_path, call, match):
    svc, http = service(tmp_path)
    svc.moderate("c1", "một câu")
    svc.moderate("c2", "câu khác")
    svc.review(2, "ALLOW", "CLEAN", "ok", "m")
    with pytest.raises(ui_client.UiError, match=match):
        call(ui_client.ModeratorClient(http, TOKEN))


def test_client_wrong_token_and_unreachable_service(tmp_path):
    _, http = service(tmp_path)
    with pytest.raises(ui_client.UiError, match="token") as e:
        ui_client.ModeratorClient(http, "sai" * 10).queue(10, 0)
    assert TOKEN not in str(e.value)
    with pytest.raises(ui_client.UiError, match="kết nối"):
        ui_client.make_client("http://127.0.0.1:9", TOKEN).health()


# --- app Streamlit -------------------------------------------------------------------

testing = pytest.importorskip("streamlit.testing.v1", reason="cần requirements-ui.txt")


def app(monkeypatch, http, token=TOKEN):
    monkeypatch.setattr(ui_client, "make_client", lambda url, tok: ui_client.ModeratorClient(http, tok))
    if token is None:
        monkeypatch.delenv("MODERATOR_TOKEN", raising=False)
    else:
        monkeypatch.setenv("MODERATOR_TOKEN", token)
    at = testing.AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def markdownish(at):
    """Mọi nội dung được Streamlit diễn giải như markdown/HTML."""
    parts = []
    for kind in ("markdown", "caption", "title", "header", "subheader", "info", "success", "warning", "error"):
        parts += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(parts)


def test_app_asks_for_a_token_and_shows_nothing_without_it(tmp_path, monkeypatch):
    svc, http = service(tmp_path)
    svc.moderate("c1", "nội dung bí mật")
    at = app(monkeypatch, http, token=None)
    assert at.sidebar.text_input and not at.text and "bí mật" not in markdownish(at)


def test_app_shows_user_text_only_as_plain_text(tmp_path, monkeypatch):
    svc, http = service(tmp_path)
    svc.moderate(HOSTILE, HOSTILE + " xyzzy")
    at = app(monkeypatch, http)
    assert any(HOSTILE in t.value for t in at.text)
    assert "evil.example" not in markdownish(at)
    assert not any("evil.example" in str(b.label) for b in at.button)


def test_app_review_flow(tmp_path, monkeypatch):
    svc, http = service(tmp_path)
    cid = svc.moderate("c1", "nội dung chờ duyệt")["case_id"]
    at = app(monkeypatch, http)
    at.sidebar.text_input(key="moderator_id").input("mod_an")
    at.selectbox(key=f"action-{cid}").select("REMOVE")
    at.selectbox(key=f"label-{cid}").select("OFFENSIVE")
    at.text_area(key=f"reason-{cid}").input("đúng là xúc phạm")
    at.button(key=f"FormSubmitter:review-{cid}-Ghi quyết định").click().run()
    assert not at.exception
    assert svc.store.get_case(cid)["review"]["moderator_id"] == "mod_an"
    assert any("trống" in s.value for s in at.success)


@pytest.mark.parametrize("missing", ["moderator", "action", "reason"])
def test_app_does_not_submit_an_incomplete_review(tmp_path, monkeypatch, missing):
    svc, http = service(tmp_path)
    cid = svc.moderate("c1", "nội dung chờ duyệt")["case_id"]
    at = app(monkeypatch, http)
    if missing != "moderator":
        at.sidebar.text_input(key="moderator_id").input("mod_an")
    if missing != "action":
        at.selectbox(key=f"action-{cid}").select("REMOVE")
    at.selectbox(key=f"label-{cid}").select("OFFENSIVE")
    if missing != "reason":
        at.text_area(key=f"reason-{cid}").input("lý do")
    at.button(key=f"FormSubmitter:review-{cid}-Ghi quyết định").click().run()
    assert svc.store.count("reviews") == 0 and at.error


def test_app_offers_requeue_when_jobs_are_dead(tmp_path, monkeypatch):
    scorer = FakeScorer(RuntimeError("down"))
    svc, http = service(tmp_path, scorer)
    dead_job(svc)
    at = app(monkeypatch, http)
    at.button(key="requeue").click().run()
    assert svc.store.job_counts()["dead"] == 0


def test_ui_is_local_only_and_listed():
    tasks = (ROOT / "tasks.py").read_text(encoding="utf-8")
    assert '"ui"' in tasks and '"--server.address", "127.0.0.1"' in tasks
    assert '"--browser.gatherUsageStats", "false"' in tasks
    assert load_config("service")["ui"]["url"].startswith("http://127.0.0.1")
    assert "streamlit==" in (ROOT / "requirements-ui.txt").read_text(encoding="utf-8")
    source = (ROOT / "services" / "moderation_ui" / "app.py").read_text(encoding="utf-8")
    for forbidden in ("unsafe_allow_html", "sqlite3", "services.moderation.store", "st.markdown", "st.html"):
        assert forbidden not in source, forbidden
