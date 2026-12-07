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


# --- Mục 2: Truy vấn (index, priority + phân trang SQL, case_texts IN theo lô) -----


def _indexed_columns(db_path, table: str) -> list[list[str]]:
    con = sqlite3.connect(db_path)
    try:
        out = []
        for idx in con.execute(f"PRAGMA index_list('{table}')").fetchall():
            name = idx[1]
            cols = [r[2] for r in con.execute(f"PRAGMA index_info('{name}')").fetchall()]
            out.append(cols)
        return out
    finally:
        con.close()


def test_indexes_exist_on_moderation_cases_status_and_jobs_status_next_attempt_at(tmp_path):
    db_path = tmp_path / "idx.sqlite3"
    Store(db_path)
    assert ["status"] in _indexed_columns(db_path, "moderation_cases")
    assert ["status", "next_attempt_at"] in _indexed_columns(db_path, "jobs")


def _python_reference_queue(db_path, q: dict, now: float, limit: int, offset: int) -> dict:
    """Cách tính Python gốc trước khi chuyển priority + ORDER BY/LIMIT/OFFSET vào SQL."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        sql = ("SELECT c.id AS case_id, c.content_id, c.content_version, c.text, c.created_at, "
               "d.action, d.label, d.zone, d.p_toxic, d.degraded, "
               "(SELECT COUNT(*) FROM user_reports r WHERE r.case_id = c.id) AS report_count "
               "FROM moderation_cases c JOIN decisions d "
               "ON d.id = (SELECT MAX(id) FROM decisions WHERE case_id = c.id) "
               "WHERE c.status = 'open'")
        rows = [{**dict(r), "degraded": bool(r["degraded"])} for r in con.execute(sql)]
    finally:
        con.close()

    items = []
    for c in rows:
        age = max(0.0, now - c["created_at"]) / 3600
        p = q["p_floor"] if c["p_toxic"] is None else max(c["p_toxic"], q["p_floor"])
        c["age_hours"] = age
        c["priority"] = (q["severity"][c["label"]] * p * (1 + age / q["age_scale_hours"])
                         + q["report_weight"] * c["report_count"])
        items.append(c)
    items.sort(key=lambda c: (-c["priority"], c["case_id"]))
    return {"total": len(items), "items": items[offset:offset + limit]}


def test_sql_queue_matches_python_reference_and_paginates_in_sql(tmp_path, monkeypatch):
    from services.moderation.worker import Worker

    db_path = tmp_path / "q.sqlite3"
    clock = Clock(2_000_000.0)
    scorer = FakeScorer(0.95)
    store = Store(db_path, clock=clock)
    svc = make(tmp_path, scorer, store=store)
    n_reopen = svc.cfg["reports"]["reopen_threshold"]

    # 1. Case CLEAN từng đóng nhưng được mở lại bởi đủ N báo cáo (p_toxic < p_floor)
    scorer.p = 0.05
    reopened = svc.moderate("reopened_clean", "bài lọt lưới")["case_id"]
    for i in range(n_reopen + 1):
        svc.report_content(reopened, "vi phạm", f"rep_{i}")
    clock.t += 5400.0

    # 2. Case OFFENSIVE và HATE ở nhiều xác suất, tuổi và số báo cáo khác nhau
    specs = [
        ("off_1", "chào một", 0.91, 0, 7200.0),
        ("off_2", "chào hai", 0.96, 2, 1800.0),
        ("hate_1", "đồ xyzzy một", 0.50, 0, 3600.0),  # p_toxic == p_floor
        ("hate_2", "đồ xyzzy hai", 0.42, 1, 900.0),   # p_toxic < p_floor nhưng vào queue do HATE >= low=0.4
        ("hate_3", "đồ xyzzy ba", 0.98, 3, 600.0),
    ]
    for cid_str, text, prob, n_rep, dt in specs:
        scorer.p = prob
        cid = svc.moderate(cid_str, text)["case_id"]
        for r_idx in range(n_rep):
            svc.report_content(cid, "báo cáo", f"u_{cid_str}_{r_idx}")
        clock.t += dt

    # 3. Hai case bằng điểm tuyệt đối (cùng thời điểm, cùng p_toxic, cùng nhãn) để kiểm tie-break theo case_id ASC
    scorer.p = 0.93
    tie_a = svc.moderate("tie_a", "câu hòa một")["case_id"]
    tie_b = svc.moderate("tie_b", "câu hòa hai")["case_id"]
    assert tie_a < tie_b

    # 4. Case degraded (p_toxic IS NULL) và một case degraded đã được worker chấm lại (2 quyết định trên cùng case)
    scorer.p = RuntimeError("down")
    svc.moderate("deg_stay", "đồ xyzzy lỗi")
    rescored = svc.moderate("deg_rescored", "đồ xyzzy chấm lại")["case_id"]
    scorer.p = 0.88
    # Chỉ chấm lại đúng job của deg_rescored: đặt job đầu về sau
    con = sqlite3.connect(db_path)
    con.execute("UPDATE jobs SET next_attempt_at = ? WHERE case_id != ?", (clock.t + 99999, rescored))
    con.commit()
    con.close()
    assert Worker(svc).run_once()

    # 5. Case ở tương lai (created_at > now -> age_hours phải kẹp về 0.0), cộng với case closed/resolved/pending bị loại
    scorer.p = 0.94
    svc.moderate("future_case", "tương lai")
    clock.t -= 300.0  # lùi đồng hồ để future_case có created_at > now

    scorer.p = 0.05
    svc.moderate("closed_ignored", "đã đóng")
    scorer.p = 0.95
    res_cid = svc.moderate("resolved_ignored", "đã duyệt")["case_id"]
    svc.review(res_cid, "ALLOW", "CLEAN", "ổn", "mod1")
    svc.enqueue("pending_ignored", "chờ worker")

    # Theo dõi câu lệnh SQL khi gọi svc.queue để chứng minh ORDER BY + LIMIT + OFFSET chạy trong SQLite
    executed_sql: list[str] = []
    orig_connect = store._connect

    from contextlib import contextmanager

    @contextmanager
    def traced_connect():
        with orig_connect() as c:
            c.set_trace_callback(executed_sql.append)
            try:
                yield c
            finally:
                c.set_trace_callback(None)

    monkeypatch.setattr(store, "_connect", traced_connect)

    for limit, offset in ((3, 0), (3, 3), (4, 2), (20, 0), (5, 50)):
        executed_sql.clear()
        got = svc.queue(limit=limit, offset=offset)
        want = _python_reference_queue(db_path, svc.cfg["queue"], clock.t, limit, offset)
        assert got["total"] == want["total"]
        assert [i["case_id"] for i in got["items"]] == [i["case_id"] for i in want["items"]]
        for g, w in zip(got["items"], want["items"]):
            assert set(g) == set(w)
            for k in w:
                if isinstance(w[k], float):
                    assert g[k] == pytest.approx(w[k], rel=1e-14, abs=1e-14), (k, g, w)
                else:
                    assert g[k] == w[k] and type(g[k]) is type(w[k]), (k, g, w)
        select_queries = [s.upper() for s in executed_sql if "SELECT" in s.upper()]
        assert any("ORDER BY" in s and "LIMIT" in s and "OFFSET" in s for s in select_queries), select_queries


def test_case_texts_uses_single_in_query_and_batches_over_sqlite_param_limit(tmp_path, monkeypatch):
    db_path = tmp_path / "texts.sqlite3"
    store = Store(db_path)

    # Trống -> không chạy câu SELECT nào
    executed: list[str] = []
    orig_connect = store._connect

    from contextlib import contextmanager

    @contextmanager
    def traced_connect():
        with orig_connect() as c:
            if hasattr(c, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_VARIABLE_NUMBER"):
                c.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
            c.set_trace_callback(executed.append)
            try:
                yield c
            finally:
                c.set_trace_callback(None)

    # Chèn nhanh 1205 dòng để vượt giới hạn 999 tham số của SQLite
    con = sqlite3.connect(db_path)
    con.executemany(
        "INSERT INTO moderation_cases (id, content_id, content_version, text, text_sha256, "
        "is_new_account, status, created_at) VALUES (?, ?, 1, ?, 'sha', 0, 'closed', 1.0)",
        [(i, f"c_{i}", f"văn bản {i}") for i in range(1, 1206)],
    )
    con.commit()
    con.close()

    monkeypatch.setattr(store, "_connect", traced_connect)

    assert store.case_texts([]) == []
    assert not [s for s in executed if "SELECT" in s.upper()]

    # <= giới hạn tham số: đúng MỘT câu SELECT ... WHERE id IN (...) và giữ đúng thứ tự ids truyền vào
    executed.clear()
    small_ids = [25, 3, 19, 7, 1]
    got_small = store.case_texts(small_ids)
    selects_small = [s for s in executed if "SELECT" in s.upper()]
    assert len(selects_small) == 1 and " IN (" in selects_small[0].upper()
    assert got_small == [{"case_id": i, "text": f"văn bản {i}"} for i in small_ids]

    # > 999 tham số: tự chia lô, không văng OperationalError (too many SQL variables), giữ nguyên thứ tự
    executed.clear()
    large_ids = list(range(1205, 0, -1))
    got_large = store.case_texts(large_ids)
    selects_large = [s for s in executed if "SELECT" in s.upper()]
    assert 2 <= len(selects_large) <= 3
    assert all(" IN (" in s.upper() for s in selects_large)
    assert got_large == [{"case_id": i, "text": f"văn bản {i}"} for i in large_ids]


# --- Mục 3: Pool chấm điểm (ThreadPoolExecutor + tắt sạch khi scorer treo) ---------


def test_service_reuses_single_thread_pool_executor_across_calls(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    seen_threads: set[int] = set()

    class RecordingScorer(FakeScorer):
        def score(self, text):
            seen_threads.add(threading.get_ident())
            return 0.2

    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"]["max_inflight"] = 2
    svc = make(tmp_path, RecordingScorer(), cfg=cfg)
    try:
        pools = [v for v in vars(svc).values() if isinstance(v, ThreadPoolExecutor)]
        assert len(pools) == 1, "ModerationService phải tạo một ThreadPoolExecutor duy nhất"
        pool = pools[0]
        assert pool._max_workers == 2

        for i in range(25):
            r = svc.moderate(f"c_{i}", f"nội dung {i}")
            assert not r["degraded"]
        assert 1 <= len(seen_threads) <= 2
        assert any(v is pool for v in vars(svc).values())
    finally:
        if hasattr(svc, "close"):
            svc.close()


def test_pool_preserves_timeout_slots_and_circuit_breaker(tmp_path):
    import threading

    gate1, gate2 = threading.Event(), threading.Event()
    entered1, entered2 = threading.Event(), threading.Event()

    class ControlledScorer(FakeScorer):
        def score(self, text):
            if text == "treo 1":
                entered1.set()
                gate1.wait(10)
                return 0.1
            if text == "treo 2":
                entered2.set()
                gate2.wait(10)
                return 0.1
            if text == "lỗi":
                raise ValueError("hỏng")
            return 0.2

    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"].update(timeout_s=0.05, max_inflight=2)
    cfg["breaker"].update(failure_threshold=2, open_s=30)
    svc = make(tmp_path, ControlledScorer(), cfg=cfg)
    try:
        # 1 lệnh treo giữ 1 chỗ; chỗ thứ 2 vẫn chấm bình thường và xóa chuỗi lỗi breaker
        assert svc.moderate("a1", "treo 1")["trace"]["fallback_reason"] == "scorer_timeout"
        assert entered1.is_set()
        ok = svc.moderate("a2", "nhanh")
        assert ok["degraded"] is False and svc.breaker.state == "closed"

        # Lệnh treo thứ 2 lấp đầy 2 chỗ -> lệnh thứ 3 bị từ chối ngay với scorer_busy
        assert svc.moderate("a3", "treo 2")["trace"]["fallback_reason"] == "scorer_timeout"
        assert entered2.is_set()
        assert svc.moderate("a4", "nhanh")["trace"]["fallback_reason"] == "scorer_busy"

        # Nhả 2 luồng treo -> trả lại _slots; thêm 1 lỗi nữa (tổng 2 lỗi liên tiếp) -> mở breaker
        gate1.set()
        gate2.set()
        for _ in range(50):
            if svc._slots._value == 2:
                break
            threading.Event().wait(0.01)
        assert svc.moderate("a5", "lỗi")["trace"]["fallback_reason"] == "scorer_error"
        assert svc.breaker.state == "open"
        assert svc.moderate("a6", "nhanh")["trace"]["fallback_reason"] == "breaker_open"
    finally:
        gate1.set()
        gate2.set()
        if hasattr(svc, "close"):
            svc.close()


def test_hung_scorer_never_blocks_service_or_process_shutdown(tmp_path):
    import subprocess
    import sys
    import time
    from src.common.config import ROOT

    code = f"""
import copy, secrets, threading
from pathlib import Path
from fastapi.testclient import TestClient
from src.common.config import load_config
from services.moderation.app import create_app
from tests.test_service_core import FakeScorer, make

started = threading.Event()
never = threading.Event()

class ForeverHang(FakeScorer):
    def score(self, text):
        started.set()
        never.wait()
        return 0.1

cfg = copy.deepcopy(load_config("service"))
cfg["scorer"].update(timeout_s=0.05, max_inflight=2)
svc = make(Path({str(tmp_path)!r}), ForeverHang(), cfg=cfg)
with TestClient(create_app(svc, secrets.token_hex(16), run_worker=True)) as client:
    res = client.post("/moderate", json={{"content_id": "hang1", "text": "chào"}})
    assert res.status_code == 200
    assert res.json()["trace"]["fallback_reason"] == "scorer_timeout"
    assert started.is_set()
print("SHUTDOWN_OK")
"""
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=15)
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr
    assert "SHUTDOWN_OK" in proc.stdout
    assert elapsed < 15


# --- Mục 4: PhoBERT scorer pad theo độ dài thật khi suy luận ------------------------


def test_phobert_scorer_pads_to_actual_length_and_matches_max_length_scores(tmp_path):
    torch = pytest.importorskip("torch", reason="cần requirements-train.txt")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("underthesea")
    import numpy as np

    from services.moderation.phobert_scorer import PhoBertScorer
    from src.data.preprocess import normalize_text
    from src.moderation.train_phobert import segment_texts

    model_dir = tmp_path / "tiny_phobert"
    model_dir.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "đồ", "ngốc", "trời", "đẹp", "chào", "bạn", "ngoo", "quá"]
    (model_dir / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(str(model_dir / "vocab.txt"), do_lower_case=False).save_pretrained(model_dir)
    torch.manual_seed(7)
    cfg = transformers.BertConfig(
        vocab_size=len(words), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=32, num_labels=2,
    )
    transformers.BertForSequenceClassification(cfg).save_pretrained(model_dir)
    cal_path = tmp_path / "cal.json"
    cal_path.write_text('{"metrics": {"temperature": 1.4}}', encoding="utf-8")

    preprocess_cfg = load_config("data")["preprocess"]
    max_len = 64
    scorer = PhoBertScorer.load(
        model_dir=model_dir, calibration_path=cal_path, model_version="tiny",
        preprocess_cfg=preprocess_cfg, bounds=(0.05, 20.0), segmenter="underthesea",
        max_len=max_len, expected_sha256_prefix=None,
    )

    seen_lengths: list[int] = []
    orig_model = scorer._model

    class LengthSpy:
        def __call__(self, **batch):
            seen_lengths.append(int(batch["input_ids"].shape[1]))
            return orig_model(**batch)

    scorer._model = LengthSpy()

    tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ref_model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    ).eval()

    samples = [
        "chào",
        "Chào @an bạn ngooooo http://x.vn",
        "trời đẹp quá bạn ơi chào bạn",
        "đồ ngốc trời đẹp chào bạn " * 20,  # dài hơn max_len -> cắt đúng max_len
    ]
    for text in samples:
        seen_lengths.clear()
        got = scorer.score(text)
        assert len(seen_lengths) == 1

        cleaned = normalize_text(text, preprocess_cfg)
        seg = segment_texts([cleaned], "underthesea")
        unpadded_ids = tok(seg, truncation=True, max_length=max_len, padding=False)["input_ids"][0]
        assert seen_lengths[0] == len(unpadded_ids), (
            f"phải pad theo độ dài thật ({len(unpadded_ids)}), không phải max_len ({max_len}); nhận {seen_lengths[0]}"
        )

        padded_batch = tok(seg, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            lg = ref_model(**padded_batch).logits[0].double()
        z = float(lg[1] - lg[0]) / 1.4
        want = float(1.0 / (1.0 + np.exp(-z)))
        assert got == pytest.approx(want, abs=1e-6)

    # Câu ngắn thật sự ngắn hơn hẳn max_len
    seen_lengths.clear()
    scorer.score("chào bạn")
    assert seen_lengths[0] < 10 < max_len


# --- Mục 5: Fail-closed khi chạy thật (công tắc bắt buộc đủ cả hai token) -----------


def test_default_auth_config_keeps_demo_mode_without_tokens(tmp_path, monkeypatch):
    cfg = load_config("service")
    assert cfg["auth"]["require_tokens"] is False
    monkeypatch.setattr(app_module, "build_service", lambda: make(tmp_path, FakeScorer(0.1)))
    for key in (cfg["auth"]["token_env"], cfg["auth"]["backend_token_env"], cfg["auth"]["require_tokens_env"]):
        monkeypatch.delenv(key, raising=False)

    c = TestClient(app_module.create_default_app())
    assert c.get("/health").json()["backend_auth"] is False
    assert c.post("/moderate", json={"content_id": "demo1", "text": "chào"}).status_code == 200
    assert c.get("/queue").status_code == 503


@pytest.mark.parametrize("mod_tok,back_tok", [
    (None, None),
    (MOD_TOKEN, None),
    (MOD_TOKEN, ""),
    (MOD_TOKEN, "   "),
    (MOD_TOKEN, "quangan123"),
    (None, secrets.token_hex(16)),
    ("", secrets.token_hex(16)),
    ("   ", secrets.token_hex(16)),
    ("quangan123", secrets.token_hex(16)),
])
@pytest.mark.parametrize("via", ["config", "env"])
def test_fail_closed_refuses_startup_when_moderator_or_backend_token_missing(tmp_path, monkeypatch, mod_tok, back_tok, via):
    cfg = copy.deepcopy(load_config("service"))
    auth = cfg["auth"]
    if via == "config":
        auth["require_tokens"] = True
        monkeypatch.delenv(auth["require_tokens_env"], raising=False)
    else:
        monkeypatch.setenv(auth["require_tokens_env"], "true")

    if mod_tok is None:
        monkeypatch.delenv(auth["token_env"], raising=False)
    else:
        monkeypatch.setenv(auth["token_env"], mod_tok)
    if back_tok is None:
        monkeypatch.delenv(auth["backend_token_env"], raising=False)
    else:
        monkeypatch.setenv(auth["backend_token_env"], back_tok)

    monkeypatch.setattr(app_module, "build_service", lambda: make(tmp_path, FakeScorer(0.1), cfg=cfg))
    with pytest.raises(RuntimeError) as exc_info:
        app_module.create_default_app()
    # Không được rò rỉ giá trị token hợp lệ ra thông báo lỗi
    for secret in (mod_tok, back_tok):
        if secret and len(secret.strip()) >= auth["min_token_chars"]:
            assert secret not in str(exc_info.value)


def test_fail_closed_env_typo_also_refuses_startup_and_valid_pair_starts(tmp_path, monkeypatch):
    cfg = copy.deepcopy(load_config("service"))
    auth = cfg["auth"]
    back_token = secrets.token_hex(16)
    monkeypatch.setattr(app_module, "build_service", lambda: make(tmp_path, FakeScorer(0.1), cfg=cfg))

    # Gõ sai giá trị công tắc môi trường (vd "ture") cũng phải fail-closed thay vì lặng lẽ mở demo
    monkeypatch.setenv(auth["require_tokens_env"], "ture")
    with pytest.raises((RuntimeError, ValueError)):
        app_module.create_default_app()

    # Đặt đủ cả hai token hợp lệ -> khởi động thành công và khóa cả hai nhóm endpoint
    monkeypatch.setenv(auth["require_tokens_env"], "1")
    monkeypatch.setenv(auth["token_env"], MOD_TOKEN)
    monkeypatch.setenv(auth["backend_token_env"], back_token)
    c = TestClient(app_module.create_default_app())
    assert c.get("/health").json()["backend_auth"] is True
    assert c.post("/moderate", json={"content_id": "p1", "text": "chào"}).status_code == 401
    assert c.post("/moderate", json={"content_id": "p1", "text": "chào"},
                  headers={"Authorization": f"Bearer {back_token}"}).status_code == 200
    assert c.get("/queue").status_code == 401
    assert c.get("/queue", headers=MOD_AUTH).status_code == 200


@pytest.mark.parametrize("mutate", [
    lambda c: c["auth"].update(require_tokens="true"),
    lambda c: c["auth"].update(require_tokens=1),
    lambda c: c["auth"].update(require_tokens_env=""),
])
def test_invalid_fail_closed_auth_config_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


# --- Mục 6: Che dữ liệu cá nhân ([REDACTED], redacted_at, giữ hash + nhật ký) ------


def test_redaction_disabled_by_default_and_dry_run_modifies_nothing(tmp_path, capsys):
    import scripts.redact_pii as redact_pii

    cfg = load_config("service")
    assert cfg["retention"]["enabled"] is False
    assert cfg["retention"]["redact_after_days"] > 0

    db_path = tmp_path / "r.sqlite3"
    clock = Clock(10_000_000.0)
    store = Store(db_path, clock=clock)
    svc = make(tmp_path, FakeScorer(0.05), store=store)

    c1 = svc.moderate("old_closed", "số điện thoại 0901234567")["case_id"]
    svc.scorer.p = 0.96
    c2 = svc.moderate("old_resolved", "email a@b.vn")["case_id"]
    svc.review(c2, "REMOVE", "OFFENSIVE", "xúc phạm", "mod1")
    clock.t += 120 * 86400.0

    # Mặc định tắt: gọi lệnh không có --enable (và config retention.enabled=false) -> từ chối, không đụng DB
    code = redact_pii.main(["--db", str(db_path), "--days", "30"], clock=clock)
    assert code == 2
    assert store.get_case(c1)["text"] == "số điện thoại 0901234567"
    assert store.get_case(c1)["redacted_at"] is None

    # --dry-run báo đúng số lượng sẽ che nhưng không sửa DB
    capsys.readouterr()
    code_dry = redact_pii.main(["--db", str(db_path), "--days", "30", "--dry-run"], clock=clock)
    out = capsys.readouterr().out
    assert code_dry == 0 and "2" in out
    assert store.get_case(c1)["text"] == "số điện thoại 0901234567" and store.get_case(c1)["redacted_at"] is None
    assert store.get_case(c2)["text"] == "email a@b.vn" and store.get_case(c2)["redacted_at"] is None


def test_redaction_replaces_text_records_timestamp_and_keeps_hash_decisions_and_reviews(tmp_path):
    from services.moderation.service import IdempotencyConflict

    db_path = tmp_path / "redact_cases.sqlite3"
    clock = Clock(5_000_000.0)
    store = Store(db_path, clock=clock)
    svc = make(tmp_path, FakeScorer(0.05), store=store)

    # 1. Case closed quá 30 ngày -> PHẢI CHE
    old_closed = svc.moderate("c_old_closed", "văn bản cá nhân 1")["case_id"]
    sha_closed = store.get_case(old_closed)["text_sha256"]
    decisions_closed_before = store.get_case(old_closed)["decisions"]

    # 2. Case resolved quá 30 ngày -> PHẢI CHE, giữ nguyên decisions + reviews
    svc.scorer.p = 0.96
    old_resolved = svc.moderate("c_old_resolved", "văn bản cá nhân 2")["case_id"]
    svc.review(old_resolved, "REMOVE", "OFFENSIVE", "lý do duyệt", "mod_a")
    sha_resolved = store.get_case(old_resolved)["text_sha256"]
    decisions_resolved_before = store.get_case(old_resolved)["decisions"]
    review_resolved_before = store.get_case(old_resolved)["review"]

    # 3. Case open cũ, pending cũ, và resolved cũ nhưng đang có appeal open -> KHÔNG ĐƯỢC CHE
    old_open = svc.moderate("c_old_open", "đang chờ duyệt")["case_id"]
    old_pending = svc.enqueue("c_old_pending", "chờ worker")["case_id"]
    old_appealed = svc.moderate("c_old_appealed", "đang kháng nghị")["case_id"]
    svc.review(old_appealed, "REMOVE", "OFFENSIVE", "gỡ", "mod_a")
    svc.appeal(old_appealed, "xin xem xét lại")

    # 4. Case tạo đã 40 ngày nhưng moderator mới đóng (resolved) cách đây 5 ngày -> KHÔNG ĐƯỢC CHE
    late_reviewed = svc.moderate("c_late_reviewed", "mới đóng gần đây")["case_id"]
    clock.t += 35 * 86400.0
    svc.review(late_reviewed, "ALLOW", "CLEAN", "ổn", "mod_b")

    # 5. Case closed mới 5 ngày -> KHÔNG ĐƯỢC CHE
    svc.scorer.p = 0.05
    recent_closed = svc.moderate("c_recent_closed", "mới đóng")["case_id"]

    clock.t += 5 * 86400.0  # tổng: nhóm đầu đã đóng 40 ngày (> 30), nhóm sau mới đóng 5 ngày (< 30)
    redact_time = clock.t

    summary = store.redact_closed_cases(older_than_days=30, dry_run=False)
    assert summary["matched"] == 2 and summary["redacted"] == 2 and summary["dry_run"] is False

    c_closed_after = store.get_case(old_closed)
    assert c_closed_after["text"] == "[REDACTED]"
    assert c_closed_after["redacted_at"] == pytest.approx(redact_time)
    assert c_closed_after["text_sha256"] == sha_closed
    assert c_closed_after["decisions"] == decisions_closed_before

    c_resolved_after = store.get_case(old_resolved)
    assert c_resolved_after["text"] == "[REDACTED]"
    assert c_resolved_after["redacted_at"] == pytest.approx(redact_time)
    assert c_resolved_after["text_sha256"] == sha_resolved
    assert c_resolved_after["decisions"] == decisions_resolved_before
    assert c_resolved_after["review"] == review_resolved_before

    # Các case chưa đủ điều kiện giữ nguyên văn bản gốc và redacted_at = None
    for cid, expected_text in (
        (old_open, "đang chờ duyệt"),
        (old_pending, "chờ worker"),
        (old_appealed, "đang kháng nghị"),
        (late_reviewed, "mới đóng gần đây"),
        (recent_closed, "mới đóng"),
    ):
        unchanged = store.get_case(cid)
        assert unchanged["text"] == expected_text and unchanged["redacted_at"] is None

    # Idempotency qua text_sha256 vẫn hoạt động bình thường sau khi che văn bản gốc
    replay = svc.moderate("c_old_closed", "văn bản cá nhân 1")
    assert replay["replayed"] is True and replay["case_id"] == old_closed
    with pytest.raises(IdempotencyConflict):
        svc.moderate("c_old_closed", "văn bản khác")

    # Không xuất "[REDACTED]" vào tập nhãn phản hồi cho retrain
    exported_texts = [item["text"] for item in svc.export_labels(0, 100)["items"]]
    assert "[REDACTED]" not in exported_texts

    # Chạy lại lần hai không ghi đè redacted_at cũ
    clock.t += 86400.0
    again = store.redact_closed_cases(older_than_days=30, dry_run=False)
    assert again["redacted"] == 0
    assert store.get_case(old_closed)["redacted_at"] == pytest.approx(redact_time)


def test_redact_cli_enable_tasks_wiring_and_v5_migration(tmp_path):
    import scripts.redact_pii as redact_pii
    from src.common.config import ROOT

    # Nâng cấp DB v5 (chưa có cột redacted_at) lên v6 giữ nguyên dữ liệu + bản sao lưu
    v5_path = tmp_path / "v5.sqlite3"
    con = sqlite3.connect(v5_path, isolation_level=None)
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
            reporter_id TEXT,
            reason TEXT NOT NULL,
            created_at REAL NOT NULL,
            UNIQUE (case_id, reporter_id)
        );
    """)
    con.execute("INSERT INTO moderation_cases VALUES (1, 'c1', 1, 'thông tin nhạy cảm', 'sha1', 0, 'u1', 'closed', 100.0)")
    con.execute("PRAGMA user_version=5")
    con.close()

    clock = Clock(100.0 + 45 * 86400.0)
    assert redact_pii.main(["--db", str(v5_path), "--days", "0", "--enable"], clock=clock) == 1
    assert redact_pii.main(["--db", str(v5_path), "--days", "30", "--enable"], clock=clock) == 0

    backups = list(tmp_path.glob("v5.sqlite3.bak-v5-*"))
    assert len(backups) == 1
    store = Store(v5_path, clock=clock)
    case = store.get_case(1)
    assert case["text"] == "[REDACTED]" and case["redacted_at"] == pytest.approx(clock.t) and case["text_sha256"] == "sha1"
    assert '"redact"' in (ROOT / "tasks.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("mutate", [
    lambda c: c["retention"].update(enabled="false"),
    lambda c: c["retention"].update(redact_after_days=0),
    lambda c: c["retention"].update(redact_after_days=-10),
    lambda c: c["retention"].update(redact_after_days=True),
])
def test_invalid_retention_config_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())





