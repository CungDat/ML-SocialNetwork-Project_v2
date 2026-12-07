"""Đợt 1 vá service (production hardening): báo cáo có reporter_id, truy vấn SQL, pool chấm điểm,
PhoBERT dynamic padding, fail-closed auth, và che dữ liệu cá nhân. Dữ liệu giả cho test.
"""
from __future__ import annotations

import copy
import secrets
import sqlite3

import pytest

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402
from services.moderation import app as app_module  # noqa: E402
from services.moderation import store as store_module  # noqa: E402
from services.moderation.app import create_app  # noqa: E402
from services.moderation.service import InvalidContent, validate_service_config  # noqa: E402
from services.moderation.store import Store  # noqa: E402
from tests.test_service_core import FakeScorer, make  # noqa: E402

MOD_TOKEN = secrets.token_hex(16)
MOD_AUTH = {"Authorization": f"Bearer {MOD_TOKEN}"}


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def build_env(tmp_path, p=0.1, cfg=None):
    clock = Clock()
    scorer = FakeScorer(p)
    store = Store(tmp_path / "m.sqlite3", clock=clock)
    svc = make(tmp_path, scorer, cfg=cfg, store=store)
    client = TestClient(create_app(svc, MOD_TOKEN))
    return client, svc, scorer, clock


# --- Mục 1: Báo cáo có người báo cáo (reporter_id) --------------------------------


def test_report_uses_dedicated_schema_and_validates_reporter_id(tmp_path):
    assert hasattr(app_module, "ReportIn"), "cần schema ReportIn riêng, không dùng chung AppealIn"
    assert app_module.ReportIn is not app_module.AppealIn
    assert not issubclass(app_module.ReportIn, app_module.AppealIn)

    client, svc, *_ = build_env(tmp_path, p=0.1)
    cid = svc.moderate("c1", "nội dung bình thường")["case_id"]

    for bad in (
        {"reason": "thiếu reporter_id"},
        {"reporter_id": "u1"},
        {"reporter_id": "", "reason": "rỗng"},
        {"reporter_id": "   ", "reason": "khoảng trắng"},
        {"reporter_id": "u" * 201, "reason": "quá dài"},
        {"reporter_id": 123, "reason": "sai kiểu"},
        {"reporter_id": "u1", "reason": ""},
        {"reporter_id": "u1", "reason": "ok", "extra": 1},
    ):
        r = client.post(f"/cases/{cid}/report", json=bad)
        assert r.status_code == 422, (bad, r.text)
    assert svc.store.count("user_reports") == 0

    # /appeal vẫn giữ AppealIn riêng (không nhận reporter_id)
    svc.scorer.p = 0.95
    open_cid = svc.moderate("c2", "đồ xyzzy")["case_id"]
    svc.review(open_cid, "REMOVE", "HATE", "vi phạm", "mod1")
    assert client.post(f"/cases/{open_cid}/appeal", json={"reason": "nhầm", "reporter_id": "u1"}).status_code == 422
    assert client.post(f"/cases/{open_cid}/appeal", json={"reason": "nhầm"}).status_code == 201


def test_duplicate_report_by_same_reporter_is_rejected_and_unique_in_db(tmp_path):
    client, svc, *_ = build_env(tmp_path, p=0.1)
    c1 = svc.moderate("c1", "câu một")["case_id"]
    c2 = svc.moderate("c2", "câu hai")["case_id"]

    r1 = client.post(f"/cases/{c1}/report", json={"reporter_id": "user_a", "reason": "spam"})
    assert r1.status_code == 201
    dup = client.post(f"/cases/{c1}/report", json={"reporter_id": "user_a", "reason": "báo lại"})
    assert dup.status_code == 409
    assert svc.store.count("user_reports") == 1

    # Cùng reporter_id nhưng khác case vẫn hợp lệ
    r2 = client.post(f"/cases/{c2}/report", json={"reporter_id": "user_a", "reason": "spam"})
    assert r2.status_code == 201
    assert svc.store.count("user_reports") == 2

    # Ràng buộc UNIQUE(case_id, reporter_id) ngay ở tầng SQLite
    con = sqlite3.connect(tmp_path / "m.sqlite3")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("INSERT INTO user_reports (case_id, reporter_id, reason, created_at) VALUES (?, ?, ?, ?)",
                        (c1, "user_a", "trực tiếp", 1.0))
    finally:
        con.close()


def test_closed_case_reopens_only_after_n_independent_reporters(tmp_path):
    cfg = copy.deepcopy(load_config("service"))
    threshold = cfg["reports"]["reopen_threshold"]
    assert threshold >= 2, "mặc định cần ít nhất 2 người báo cáo độc lập để mở lại case closed"

    client, svc, *_ = build_env(tmp_path, p=0.05, cfg=cfg)
    cid = svc.moderate("c1", "máy cho qua")["case_id"]
    assert svc.store.get_case(cid)["status"] == "closed"

    for i in range(1, threshold):
        res = client.post(f"/cases/{cid}/report", json={"reporter_id": f"u{i}", "reason": "xấu"})
        assert res.status_code == 201
        assert res.json()["status"] == "closed"
        assert svc.queue()["total"] == 0

    # Người cũ báo lại không được tính thêm
    assert client.post(f"/cases/{cid}/report", json={"reporter_id": "u1", "reason": "lặp"}).status_code == 409
    assert svc.store.get_case(cid)["status"] == "closed"

    # Đủ người báo cáo độc lập thứ N -> mở lại
    nth = client.post(f"/cases/{cid}/report", json={"reporter_id": f"u{threshold}", "reason": "đủ ngưỡng"})
    assert nth.status_code == 201
    assert nth.json()["status"] == "open"
    assert svc.queue()["total"] == 1

    # Sau khi moderator đã kết luận (resolved), thêm đủ N người báo cáo mới cũng không tự mở lại
    svc.review(cid, "ALLOW", "CLEAN", "ổn", "mod1")
    for j in range(threshold + 1, 2 * threshold + 2):
        after = client.post(f"/cases/{cid}/report", json={"reporter_id": f"u{j}", "reason": "vẫn báo"})
        assert after.status_code == 201 and after.json()["status"] == "resolved"


def test_report_count_adds_weight_to_queue_priority(tmp_path):
    cfg = copy.deepcopy(load_config("service"))
    cfg["queue"]["report_weight"] = 0.5
    client, svc, scorer, _ = build_env(tmp_path, p=0.95, cfg=cfg)

    # Hai case cùng tuổi; c_high có p_toxic cao hơn nhưng c_reported có nhiều báo cáo
    scorer.p = 0.96
    c_high = svc.moderate("c_high", "chào một")["case_id"]
    scorer.p = 0.91
    c_reported = svc.moderate("c_reported", "chào hai")["case_id"]

    before = svc.queue()["items"]
    assert [i["case_id"] for i in before] == [c_high, c_reported]
    base_priority = before[1]["priority"]

    svc.report_content(c_reported, "báo 1", "u1")
    svc.report_content(c_reported, "báo 2", "u2")

    after = client.get("/queue", headers=MOD_AUTH).json()["items"]
    assert [i["case_id"] for i in after] == [c_reported, c_high]
    assert after[0]["priority"] == pytest.approx(base_priority + 2 * 0.5)


@pytest.mark.parametrize("mutate", [
    lambda c: c["reports"].update(reopen_threshold=0),
    lambda c: c["reports"].update(reopen_threshold=True),
    lambda c: c["queue"].update(report_weight=-0.1),
    lambda c: c["queue"].update(report_weight=True),
    lambda c: c["limits"].update(max_reporter_id_chars=0),
])
def test_invalid_report_config_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


def test_v4_database_with_legacy_reports_without_reporter_id_migrates_cleanly(tmp_path):
    path = tmp_path / "legacy_v4.sqlite3"
    con = sqlite3.connect(path, isolation_level=None)
    con.executescript("""
        CREATE TABLE moderation_cases (
            id INTEGER PRIMARY KEY,
            content_id TEXT NOT NULL,
            content_version INTEGER NOT NULL,
            text TEXT NOT NULL,
            text_sha256 TEXT NOT NULL,
            is_new_account INTEGER NOT NULL,
            author_id TEXT,
            status TEXT NOT NULL CHECK (status IN ('pending', 'closed', 'open', 'resolved')),
            created_at REAL NOT NULL,
            UNIQUE (content_id, content_version)
        );
        CREATE TABLE user_reports (
            id INTEGER PRIMARY KEY,
            case_id INTEGER NOT NULL REFERENCES moderation_cases(id),
            reason TEXT NOT NULL,
            created_at REAL NOT NULL
        );
    """)
    con.execute("INSERT INTO moderation_cases VALUES (1, 'old', 1, 'văn bản cũ', 'sha', 0, 'a1', 'closed', 10.0)")
    # Hai báo cáo cũ không có cột reporter_id trên cùng một case
    con.execute("INSERT INTO user_reports (case_id, reason, created_at) VALUES (1, 'cũ 1', 11.0)")
    con.execute("INSERT INTO user_reports (case_id, reason, created_at) VALUES (1, 'cũ 2', 12.0)")
    con.execute("PRAGMA user_version=4")
    con.close()

    store = Store(path)
    assert store.count("user_reports") == 2
    backups = list(tmp_path.glob("legacy_v4.sqlite3.bak-v4-*"))
    assert len(backups) == 1
    old_con = sqlite3.connect(backups[0])
    try:
        assert old_con.execute("PRAGMA user_version").fetchone()[0] == 4
    finally:
        old_con.close()

    new_con = sqlite3.connect(path)
    try:
        assert new_con.execute("PRAGMA user_version").fetchone()[0] == store_module.SCHEMA_VERSION
        rows = new_con.execute("SELECT reporter_id, reason FROM user_reports ORDER BY id").fetchall()
        assert rows == [(None, "cũ 1"), (None, "cũ 2")]
    finally:
        new_con.close()

    # Báo cáo mới có reporter_id hoạt động và UNIQUE(case_id, reporter_id) có hiệu lực trên DB đã nâng cấp
    svc = make(tmp_path, FakeScorer(0.05), store=store)
    n = svc.cfg["reports"]["reopen_threshold"]
    for i in range(1, n):
        assert svc.report_content(1, "báo mới", f"u{i}")["status"] == "closed"
    assert svc.report_content(1, "đủ ngưỡng", f"u{n}")["status"] == "open"
    assert store.count("user_reports") == 2 + n
