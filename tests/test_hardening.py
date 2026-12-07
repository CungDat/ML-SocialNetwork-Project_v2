"""Rà soát để chạy thực tế: giới hạn kích thước body, token cho backend, nâng cấp schema có sao lưu. Dữ liệu giả."""
import json
import secrets
import sqlite3

import pytest

from src.common.config import load_config
from services.moderation import store as store_module
from services.moderation.store import Store, StoreError
from tests.test_service_core import FakeScorer, make

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402
from services.moderation.app import create_app  # noqa: E402

MOD = secrets.token_hex(16)
BACKEND = secrets.token_hex(16)
LIMIT = load_config("service")["limits"]["max_body_bytes"]
BACKEND_CALLS = [
    ("post", "/moderate", {"content_id": "c", "text": "chào"}), ("post", "/events", {"content_id": "e", "text": "chào"}),
    ("post", "/cases/1/appeal", {"reason": "r"}), ("post", "/cases/1/report", {"reporter_id": "u1", "reason": "r"}),
]


def client(tmp_path, backend=BACKEND):
    return TestClient(create_app(make(tmp_path, FakeScorer(0.1)), MOD, backend_token=backend))


# --- giới hạn kích thước ------------------------------------------------------------

@pytest.mark.parametrize("path", ["/moderate", "/events", "/cases/1/appeal"])
def test_oversized_body_is_refused_before_it_is_read(tmp_path, path):
    c = client(tmp_path, backend=None)
    big = json.dumps({"content_id": "c", "text": "x" * (LIMIT * 2), "reason": "y"}).encode()
    r = c.post(path, content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and "x" * 50 not in r.text


def test_oversized_body_without_content_length_is_refused_too(tmp_path):
    c = client(tmp_path, backend=None)

    def chunks():
        for _ in range(LIMIT // 1000 + 5):
            yield b'{"text": "' + b"x" * 999

    r = c.post("/moderate", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_normal_requests_still_pass_and_limit_is_generous_for_the_longest_comment(tmp_path):
    c = client(tmp_path, backend=None)
    longest = load_config("service")["limits"]["max_chars"]
    assert LIMIT >= longest * 4 + 1024, "UTF-8 + JSON escape của một bình luận dài nhất phải lọt"
    text = "ệ" * longest
    assert c.post("/moderate", json={"content_id": "c", "text": text}).status_code == 200


# --- token của backend -----------------------------------------------------------------

@pytest.mark.parametrize("method,url,body", BACKEND_CALLS)
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer sai"}, {"Authorization": f"Bearer {MOD}"}])
def test_backend_endpoints_need_the_backend_token_when_one_is_configured(tmp_path, method, url, body, headers):
    c = client(tmp_path)
    assert c.request(method, url, json=body, headers=headers).status_code == 401
    assert c.app.state.service.store.count("moderation_cases") == 0


def test_backend_token_works_and_does_not_open_moderator_endpoints(tmp_path):
    c = client(tmp_path)
    ok = c.post("/moderate", json={"content_id": "c", "text": "chào"}, headers={"Authorization": f"Bearer {BACKEND}"})
    assert ok.status_code == 200
    assert c.get("/queue", headers={"Authorization": f"Bearer {BACKEND}"}).status_code == 401
    assert c.get("/queue", headers={"Authorization": f"Bearer {MOD}"}).status_code == 200


def test_health_stays_open_and_says_whether_backend_auth_is_on(tmp_path):
    assert client(tmp_path).get("/health").json()["backend_auth"] is True
    assert client(tmp_path, backend=None).get("/health").json()["backend_auth"] is False


def test_short_backend_token_is_ignored_with_open_access_reported(tmp_path):
    c = client(tmp_path, backend="ngan")
    assert c.get("/health").json()["backend_auth"] is False


def test_default_app_reads_the_backend_token_from_the_environment(tmp_path, monkeypatch):
    from services.moderation import app as app_module

    monkeypatch.setattr(app_module, "build_service", lambda: make(tmp_path, FakeScorer(0.1)))
    env = load_config("service")["auth"]["backend_token_env"]
    monkeypatch.setenv(env, BACKEND)
    c = TestClient(app_module.create_default_app())
    assert c.post("/moderate", json={"content_id": "c", "text": "chào"}).status_code == 401


# --- nâng cấp schema ----------------------------------------------------------------------

def build_old_db(path, version):
    """DB đúng như bản cũ: có dữ liệu, thiếu cột/bảng của các phiên bản sau."""
    Store(path)  # schema hiện hành
    con = sqlite3.connect(path, isolation_level=None)
    con.execute("INSERT INTO moderation_cases (content_id, content_version, text, text_sha256, is_new_account, status, "
                "created_at) VALUES ('c', 1, 'nội dung cũ', 'h', 0, 'closed', 1.0)")
    con.execute("DROP TABLE user_reports")
    con.execute("ALTER TABLE moderation_cases DROP COLUMN redacted_at")
    if version <= 2:
        for table in ("strikes", "appeals"):
            con.execute(f"DROP TABLE {table}")
        con.execute("ALTER TABLE moderation_cases DROP COLUMN author_id")
    con.execute(f"PRAGMA user_version={version}")
    con.close()


@pytest.mark.parametrize("version", [2, 3])
def test_older_database_is_migrated_keeping_data_and_a_backup(tmp_path, version):
    path = tmp_path / "m.sqlite3"
    build_old_db(path, version)
    store = Store(path)
    case = store.find_case("c", 1)
    assert case["text"] == "nội dung cũ" and case["author_id"] is None
    for table in ("strikes", "appeals", "user_reports"):
        assert store.count(table) == 0
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == store_module.SCHEMA_VERSION
    backups = list(tmp_path.glob(f"m.sqlite3.bak-v{version}-*"))
    assert len(backups) == 1
    old = sqlite3.connect(backups[0])
    assert old.execute("PRAGMA user_version").fetchone()[0] == version
    old.close()
    assert store.add_report(case["id"], "r", "u1", reopen_threshold=1)["status"] == "open"  # chức năng mới dùng được


def test_migrated_database_is_usable_by_the_service(tmp_path):
    path = tmp_path / "m.sqlite3"
    build_old_db(path, 3)
    from services.moderation.service import ModerationService  # noqa: F401

    svc = make(tmp_path, FakeScorer(0.97), store=Store(path))
    assert svc.moderate("moi", "câu mới", author_id="u1")["queued"] is True


@pytest.mark.parametrize("version", [0, 1, 99])
def test_unknown_versions_are_still_refused_and_left_untouched(tmp_path, version):
    path = tmp_path / "m.sqlite3"
    build_old_db(path, 3)
    con = sqlite3.connect(path, isolation_level=None)
    con.execute(f"PRAGMA user_version={version}")
    con.close()
    before = path.read_bytes()
    with pytest.raises(StoreError, match="schema"):
        Store(path)
    assert path.read_bytes() == before and not list(tmp_path.glob("*.bak-*"))


def test_failed_migration_restores_the_original(tmp_path, monkeypatch):
    path = tmp_path / "m.sqlite3"
    build_old_db(path, 2)
    before = sqlite3.connect(path).execute("SELECT COUNT(*) FROM moderation_cases").fetchone()[0]
    monkeypatch.setattr(store_module, "MIGRATIONS", {2: ["ALTER TABLE khong_co_bang ADD COLUMN x TEXT"], 3: []})
    with pytest.raises(StoreError):
        Store(path)
    con = sqlite3.connect(path)
    assert con.execute("PRAGMA user_version").fetchone()[0] == 2
    assert con.execute("SELECT COUNT(*) FROM moderation_cases").fetchone()[0] == before
    con.close()


# --- service gợi ý --------------------------------------------------------------------------

def test_recommendation_service_refuses_oversized_bodies():
    from services.recommendation.app import create_app as create_rec

    limit = load_config("recommendation")["limits"]["max_body_bytes"]

    class Never:
        def rank(self, *a, **k):
            raise AssertionError("không được chạy")

        def health(self):
            return {"status": "ok"}

    c = TestClient(create_rec(Never()))
    r = c.post("/rank", content=b'{"user_id": 1, "pad": "' + b"x" * (limit * 2) + b'"}',
               headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert c.get("/health").status_code == 200
