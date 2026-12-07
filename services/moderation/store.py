"""Lưu trữ SQLite. decisions và reviews chỉ được thêm (trigger chặn sửa/xóa).

Mỗi thao tác mở một kết nối riêng nên dùng được từ nhiều luồng. Mọi lỗi SQLite ra ngoài thành StoreError.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

TABLES = ("moderation_cases", "decisions", "reviews", "model_versions", "rulesets", "jobs", "strikes", "appeals", "user_reports")
SQLITE_MAX_VARS = 900  # dưới ngưỡng 999 tham số cổ điển của SQLite
REDACTED_TEXT = "[REDACTED]"

SCHEMA_VERSION = 6  # tăng khi đổi cột/ràng buộc và thêm bước vào MIGRATIONS; phiên bản lạ bị từ chối, không tự sửa
# MIGRATIONS[v]: các câu lệnh đưa DB từ phiên bản v lên v+1. Bảng/chỉ mục/trigger mới do SCHEMA (IF NOT EXISTS) tạo.
MIGRATIONS: dict[int, list[str]] = {
    2: ["ALTER TABLE moderation_cases ADD COLUMN author_id TEXT"],  # v3: strike theo tác giả (+ bảng strikes, appeals)
    3: ["CREATE TABLE IF NOT EXISTS user_reports ("
        "id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES moderation_cases(id), "
        "reason TEXT NOT NULL, created_at REAL NOT NULL)"],          # v4: bảng user_reports
    4: ["ALTER TABLE user_reports ADD COLUMN reporter_id TEXT"],     # v5: reporter_id + UNIQUE(case_id, reporter_id)
    5: ["ALTER TABLE moderation_cases ADD COLUMN redacted_at REAL"], # v6: dấu thời gian che dữ liệu cá nhân
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS moderation_cases (
    id INTEGER PRIMARY KEY,
    content_id TEXT NOT NULL,
    content_version INTEGER NOT NULL,
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    is_new_account INTEGER NOT NULL,
    author_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'closed', 'open', 'resolved')),
    created_at REAL NOT NULL,
    redacted_at REAL,
    UNIQUE (content_id, content_version)
);
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    temperature REAL NOT NULL,
    loaded_at REAL NOT NULL,
    UNIQUE (name, model_sha256, temperature)
);
CREATE TABLE IF NOT EXISTS rulesets (
    sha256 TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    loaded_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES moderation_cases(id),
    action TEXT NOT NULL,
    label TEXT NOT NULL,
    zone TEXT,
    p_toxic REAL,
    degraded INTEGER NOT NULL,
    trace_json TEXT NOT NULL,
    model_version_id INTEGER REFERENCES model_versions(id),
    ruleset_sha256 TEXT NOT NULL REFERENCES rulesets(sha256),
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL UNIQUE REFERENCES moderation_cases(id),
    moderator_id TEXT NOT NULL,
    action TEXT NOT NULL,
    label TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES moderation_cases(id),
    kind TEXT NOT NULL CHECK (kind IN ('moderate', 'rescore')),
    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'done', 'dead')),
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    lease_until REAL,
    lease_token TEXT,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS strikes (
    id INTEGER PRIMARY KEY,
    author_id TEXT NOT NULL,
    case_id INTEGER NOT NULL UNIQUE REFERENCES moderation_cases(id),
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    voided_at REAL
);
CREATE TABLE IF NOT EXISTS appeals (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL UNIQUE REFERENCES moderation_cases(id),
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'upheld', 'overturned')),
    created_at REAL NOT NULL,
    resolver_id TEXT,
    resolution TEXT,
    resolved_at REAL
);
CREATE TABLE IF NOT EXISTS user_reports (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES moderation_cases(id),
    reporter_id TEXT,
    reason TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ix_user_reports_case_reporter ON user_reports(case_id, reporter_id);
CREATE INDEX IF NOT EXISTS ix_moderation_cases_status ON moderation_cases(status);
CREATE INDEX IF NOT EXISTS ix_jobs_status_next_attempt_at ON jobs(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS ix_strikes_author ON strikes(author_id);
CREATE TRIGGER IF NOT EXISTS strikes_no_delete BEFORE DELETE ON strikes
    BEGIN SELECT RAISE(ABORT, 'strikes không được xóa'); END;
CREATE TRIGGER IF NOT EXISTS appeals_no_delete BEFORE DELETE ON appeals
    BEGIN SELECT RAISE(ABORT, 'appeals không được xóa'); END;
CREATE INDEX IF NOT EXISTS ix_decisions_case ON decisions(case_id);
CREATE TRIGGER IF NOT EXISTS decisions_no_update BEFORE UPDATE ON decisions
    BEGIN SELECT RAISE(ABORT, 'decisions chỉ được thêm'); END;
CREATE TRIGGER IF NOT EXISTS decisions_no_delete BEFORE DELETE ON decisions
    BEGIN SELECT RAISE(ABORT, 'decisions chỉ được thêm'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_update BEFORE UPDATE ON reviews
    BEGIN SELECT RAISE(ABORT, 'reviews chỉ được thêm'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_delete BEFORE DELETE ON reviews
    BEGIN SELECT RAISE(ABORT, 'reviews chỉ được thêm'); END;
"""


class StoreError(RuntimeError):
    """Không đọc/ghi được DB. Service không được trả quyết định chưa lưu."""


class AppealNotAllowed(RuntimeError):
    """Không được kháng nghị hoặc kháng nghị đã đóng (API: 409)."""


class CaseNotOpen(RuntimeError):
    """Case không ở trạng thái open (chưa từng vào hàng đợi hoặc đã có người duyệt) (API: 409)."""


class DuplicateReport(RuntimeError):
    """Cùng người báo cáo đã báo cáo case này (API: 409)."""


class Store:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time, busy_timeout_s: float = 10.0):
        self.path, self.clock, self._timeout = Path(path), clock, busy_timeout_s
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                version = con.execute("PRAGMA user_version").fetchone()[0]
                has_tables = con.execute("SELECT 1 FROM sqlite_master WHERE name='moderation_cases'").fetchone()
                if has_tables and version != SCHEMA_VERSION:
                    if version not in MIGRATIONS:
                        raise StoreError(f"DB {self.path} dùng schema phiên bản {version}, không có đường nâng lên "
                                         f"{SCHEMA_VERSION}; đổi tên file DB cũ rồi chạy lại")
                    self._migrate(con, version)
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(SCHEMA)
                con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except (OSError, sqlite3.Error) as e:
            raise StoreError(f"Không mở được DB {self.path}: {e}") from e

    def _migrate(self, con: sqlite3.Connection, version: int) -> None:
        """Sao lưu rồi nâng từng bậc trong một giao dịch; lỗi thì hoàn tác, bản sao lưu vẫn còn."""
        backup = self.path.with_name(f"{self.path.name}.bak-v{version}-{time.strftime('%Y%m%d-%H%M%S')}")
        dest = sqlite3.connect(backup)
        try:
            con.backup(dest)
        finally:
            dest.close()
        try:
            con.execute("BEGIN IMMEDIATE")
            for step in range(version, SCHEMA_VERSION):
                for statement in MIGRATIONS[step]:
                    con.execute(statement)
            con.execute("COMMIT")
        except sqlite3.Error as e:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise StoreError(f"Nâng schema {version}->{SCHEMA_VERSION} lỗi, DB giữ nguyên (bản sao lưu {backup}): "
                             f"{e}") from e

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=self._timeout, isolation_level=None)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys=ON")
            yield con
        finally:
            con.close()  # chưa COMMIT thì SQLite tự hủy giao dịch

    @contextmanager
    def _transaction(self, write: bool):
        try:
            with self._connect() as con:
                con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield con
                con.execute("COMMIT")
        except sqlite3.Error as e:
            raise StoreError(str(e)) from e

    def register_model(self, name: str, model_sha256: str, temperature: float) -> int:
        with self._transaction(write=True) as con:
            con.execute("INSERT OR IGNORE INTO model_versions (name, model_sha256, temperature, loaded_at) "
                        "VALUES (?, ?, ?, ?)", (name, model_sha256, temperature, self.clock()))
            return con.execute("SELECT id FROM model_versions WHERE name=? AND model_sha256=? AND temperature=?",
                               (name, model_sha256, temperature)).fetchone()[0]

    def register_ruleset(self, sha256: str, content: str) -> None:
        with self._transaction(write=True) as con:
            con.execute("INSERT OR IGNORE INTO rulesets (sha256, content, loaded_at) VALUES (?, ?, ?)",
                        (sha256, content, self.clock()))

    @staticmethod
    def _case(con, where: str, args: tuple) -> dict | None:
        row = con.execute(f"SELECT * FROM moderation_cases WHERE {where}", args).fetchone()
        if row is None:
            return None
        case = dict(row)
        case["is_new_account"] = bool(case["is_new_account"])
        case["decisions"] = []
        for d in con.execute("SELECT * FROM decisions WHERE case_id=? ORDER BY id", (case["id"],)):
            d = dict(d)
            d["trace"] = json.loads(d.pop("trace_json"))
            d["degraded"] = bool(d["degraded"])
            case["decisions"].append(d)
        review = con.execute("SELECT * FROM reviews WHERE case_id=?", (case["id"],)).fetchone()
        case["review"] = dict(review) if review else None
        appeal = con.execute("SELECT * FROM appeals WHERE case_id=?", (case["id"],)).fetchone()
        case["appeal"] = dict(appeal) if appeal else None
        return case

    def find_case(self, content_id: str, content_version: int) -> dict | None:
        with self._transaction(write=False) as con:
            return self._case(con, "content_id=? AND content_version=?", (content_id, content_version))

    def get_case(self, case_id: int) -> dict | None:
        with self._transaction(write=False) as con:
            return self._case(con, "id=?", (case_id,))

    def _add_decision(self, con, case_id: int, decision: dict, rescore: bool) -> None:
        con.execute(
            "INSERT INTO decisions (case_id, action, label, zone, p_toxic, degraded, trace_json, "
            "model_version_id, ruleset_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (case_id, decision["action"], decision["label"], decision["zone"], decision["p_toxic"],
             int(decision["degraded"]), json.dumps(decision["trace"], ensure_ascii=False, allow_nan=False),
             decision["model_version_id"], decision["ruleset_sha256"], self.clock()))
        if rescore:
            self._add_job(con, case_id, "rescore")

    def _add_job(self, con, case_id: int, kind: str) -> None:
        con.execute("INSERT INTO jobs (case_id, kind, status, next_attempt_at) VALUES (?, ?, 'pending', ?)",
                    (case_id, kind, self.clock()))

    def insert_case(self, content_id: str, content_version: int, text: str, text_sha256: str,
                    is_new_account: bool, status: str = "pending", decision: dict | None = None,
                    rescore: bool = False, author_id: str | None = None) -> tuple[dict, bool]:
        """Tạo case trong một giao dịch: kèm quyết định (+ job chấm lại), hoặc chờ worker (+ job moderate).
        Khóa đã có -> trả case cũ, False."""
        key = ("content_id=? AND content_version=?", (content_id, content_version))
        with self._transaction(write=True) as con:
            existing = self._case(con, *key)
            if existing:
                return existing, False
            case_id = con.execute(
                "INSERT INTO moderation_cases (content_id, content_version, text, text_sha256, is_new_account, "
                "author_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (content_id, content_version, text, text_sha256, int(is_new_account), author_id, status,
                 self.clock())).lastrowid
            if decision is None:
                self._add_job(con, case_id, "moderate")
            else:
                self._add_decision(con, case_id, decision, rescore)
            return self._case(con, *key), True

    def complete_case(self, case_id: int, decision: dict, status: str, rescore: bool) -> tuple[dict, bool]:
        """Quyết định đầu tiên cho case đang pending. Case đã được quyết định -> không ghi, False."""
        with self._transaction(write=True) as con:
            case = self._case(con, "id=?", (case_id,))
            if case["status"] != "pending":
                return case, False
            self._add_decision(con, case_id, decision, rescore)
            con.execute("UPDATE moderation_cases SET status=? WHERE id=?", (status, case_id))
            con.execute("UPDATE jobs SET status='done', lease_until=NULL, lease_token=NULL "
                        "WHERE case_id=? AND kind='moderate'", (case_id,))
            return self._case(con, "id=?", (case_id,)), True

    def queue_page(self, q: dict, limit: int, offset: int) -> dict:
        """Trang hàng đợi moderator: tính tuổi, priority, sắp xếp và phân trang ngay trong SQLite."""
        p_floor = float(q["p_floor"])
        age_scale = float(q["age_scale_hours"])
        report_weight = float(q["report_weight"])
        sev_entries = list(q["severity"].items())
        sev_case = " ".join("WHEN ? THEN ?" for _ in sev_entries)
        sev_params: list[object] = []
        for label, weight in sev_entries:
            sev_params.extend((label, float(weight)))
        sql = (
            "WITH base AS ("
            "  SELECT c.id AS case_id, c.content_id, c.content_version, c.text, c.created_at, "
            "         d.action, d.label, d.zone, d.p_toxic, d.degraded, "
            "         (SELECT COUNT(*) FROM user_reports r WHERE r.case_id = c.id) AS report_count, "
            "         CASE WHEN (? - c.created_at) > 0.0 THEN (? - c.created_at) / 3600.0 ELSE 0.0 END AS age_hours, "
            "         CASE WHEN d.p_toxic IS NULL OR d.p_toxic < ? THEN ? ELSE d.p_toxic END AS eff_p, "
            f"        CASE d.label {sev_case} END AS sev "
            "  FROM moderation_cases c "
            "  JOIN decisions d ON d.id = (SELECT MAX(id) FROM decisions WHERE case_id = c.id) "
            "  WHERE c.status = 'open'"
            "), "
            "scored AS ("
            "  SELECT case_id, content_id, content_version, text, created_at, "
            "         action, label, zone, p_toxic, degraded, report_count, age_hours, "
            "         ((sev * eff_p) * (1.0 + (age_hours / ?))) + (? * MIN(report_count, ?)) AS priority "
            "  FROM base"
            ") "
            "SELECT * FROM scored ORDER BY priority DESC, case_id ASC LIMIT ? OFFSET ?"
        )
        count_sql = ("SELECT COUNT(*) FROM moderation_cases c "
                     "WHERE c.status = 'open' AND EXISTS (SELECT 1 FROM decisions WHERE case_id = c.id)")
        with self._transaction(write=False) as con:
            now = float(self.clock())
            params = (now, now, p_floor, p_floor, *sev_params, age_scale, report_weight, int(q["report_cap"]), limit, offset)
            total = con.execute(count_sql).fetchone()[0]
            items = [{**dict(r), "degraded": bool(r["degraded"])} for r in con.execute(sql, params)]
        return {"total": total, "items": items}

    def add_review(self, case_id: int, moderator_id: str, action: str, label: str, reason: str,
                   strike_ttl_s: float | None = None) -> dict | None:
        """Ghi review và đóng case trong một giao dịch. Không có case -> None; case không open -> CaseNotOpen."""
        with self._transaction(write=True) as con:
            row = con.execute("SELECT status, author_id FROM moderation_cases WHERE id=?", (case_id,)).fetchone()
            if row is None:
                return None
            if row["status"] != "open":
                raise CaseNotOpen(f"case {case_id} đang ở trạng thái {row['status']}")
            con.execute("INSERT INTO reviews (case_id, moderator_id, action, label, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (case_id, moderator_id, action, label, reason, self.clock()))
            con.execute("UPDATE moderation_cases SET status='resolved' WHERE id=?", (case_id,))
            if strike_ttl_s is not None and row["author_id"] is not None:
                now = self.clock()
                con.execute("INSERT INTO strikes (author_id, case_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                            (row["author_id"], case_id, now, now + strike_ttl_s))
            return self._case(con, "id=?", (case_id,))

    # --- strike + kháng nghị -----------------------------------------------------
    def active_strikes(self, author_id: str) -> int:
        with self._transaction(write=False) as con:
            return con.execute("SELECT COUNT(*) FROM strikes WHERE author_id=? AND voided_at IS NULL "
                               "AND expires_at > ?", (author_id, self.clock())).fetchone()[0]

    def add_appeal(self, case_id: int, reason: str) -> dict | None:
        """Chỉ kháng nghị được quyết định hạn chế của moderator, một lần."""
        with self._transaction(write=True) as con:
            case = self._case(con, "id=?", (case_id,))
            if case is None:
                return None
            if not case["review"] or case["review"]["action"] == "ALLOW":
                raise AppealNotAllowed("chỉ kháng nghị được case moderator đã hạn chế")
            if case["appeal"]:
                raise AppealNotAllowed("case này đã được kháng nghị")
            con.execute("INSERT INTO appeals (case_id, reason, status, created_at) VALUES (?, ?, 'open', ?)",
                        (case_id, reason, self.clock()))
            return dict(con.execute("SELECT * FROM appeals WHERE case_id=?", (case_id,)).fetchone())

    def open_appeals(self) -> list[dict]:
        sql = ("SELECT a.*, c.text, r.action AS review_action, r.label AS review_label, r.reason AS review_reason, "
               "r.moderator_id AS reviewer_id FROM appeals a JOIN moderation_cases c ON c.id = a.case_id "
               "JOIN reviews r ON r.case_id = a.case_id WHERE a.status='open' ORDER BY a.id")
        with self._transaction(write=False) as con:
            return [dict(r) for r in con.execute(sql)]

    def resolve_appeal(self, appeal_id: int, outcome: str, resolver_id: str, resolution: str) -> dict | None:
        with self._transaction(write=True) as con:
            row = con.execute("SELECT * FROM appeals WHERE id=?", (appeal_id,)).fetchone()
            if row is None:
                return None
            if row["status"] != "open":
                raise AppealNotAllowed("kháng nghị đã được xử lý")
            now = self.clock()
            con.execute("UPDATE appeals SET status=?, resolver_id=?, resolution=?, resolved_at=? WHERE id=?",
                        (outcome, resolver_id, resolution, now, appeal_id))
            if outcome == "overturned":
                con.execute("UPDATE strikes SET voided_at=? WHERE case_id=? AND voided_at IS NULL",
                            (now, row["case_id"]))
            return dict(con.execute("SELECT * FROM appeals WHERE id=?", (appeal_id,)).fetchone())

    # --- job -------------------------------------------------------------------
    def claim_job(self, lease_s: float, max_attempts: int) -> dict | None:
        """Lấy một job tới hạn (hoặc hết lease). attempts tăng ngay khi lấy, nên job làm chết worker
        nhiều lần cũng sẽ thành dead."""
        # Hỏi bằng giao dịch đọc trước: worker rảnh không được giữ khóa ghi mỗi lần thăm hàng đợi
        with self._transaction(write=False) as con:
            if not con.execute("SELECT 1 FROM jobs WHERE (status='pending' AND next_attempt_at<=?) "
                               "OR (status='processing' AND lease_until<=?) LIMIT 1",
                               (self.clock(), self.clock())).fetchone():
                return None
        with self._transaction(write=True) as con:
            now = self.clock()
            con.execute("UPDATE jobs SET status='dead', last_error='lease_expired', lease_until=NULL, "
                        "lease_token=NULL WHERE status='processing' AND lease_until<=? AND attempts>=?",
                        (now, max_attempts))
            row = con.execute(
                "SELECT id FROM jobs WHERE (status='pending' AND next_attempt_at<=?) "
                "OR (status='processing' AND lease_until<=?) ORDER BY next_attempt_at, id LIMIT 1",
                (now, now)).fetchone()
            if row is None:
                return None
            con.execute("UPDATE jobs SET status='processing', attempts=attempts+1, lease_until=?, lease_token=? "
                        "WHERE id=?", (now + lease_s, uuid.uuid4().hex, row["id"]))
            return dict(con.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    @staticmethod
    def _release(con, job: dict, status: str, **fields) -> bool:
        """Chỉ người đang giữ lease mới đổi được job. Tên cột trong fields là hằng trong mã."""
        values = {"status": status, "lease_until": None, "lease_token": None, **fields}
        sets = ", ".join(f"{k}=?" for k in values)
        cur = con.execute(f"UPDATE jobs SET {sets} WHERE id=? AND status='processing' AND lease_token=?",
                          (*values.values(), job["id"], job["lease_token"]))
        return cur.rowcount == 1

    def finish_job(self, job: dict) -> None:
        with self._transaction(write=True) as con:
            self._release(con, job, "done")

    def retry_job(self, job: dict, error: str, next_attempt_at: float, dead: bool) -> None:
        with self._transaction(write=True) as con:
            self._release(con, job, "dead" if dead else "pending", last_error=error,
                          next_attempt_at=next_attempt_at)

    def defer_job(self, job: dict, next_attempt_at: float, reason: str) -> None:
        """Hoãn mà không tính lần thử."""
        with self._transaction(write=True) as con:
            self._release(con, job, "pending", last_error=reason, next_attempt_at=next_attempt_at,
                          attempts=job["attempts"] - 1)

    def apply_rescore(self, job: dict, decision: dict, status: str) -> None:
        """Nối quyết định mới nếu case chưa có người duyệt và quyết định mới nhất vẫn là fallback."""
        with self._transaction(write=True) as con:
            if not self._release(con, job, "done"):
                return
            case = self._case(con, "id=?", (job["case_id"],))
            if case["review"] or not case["decisions"][-1]["degraded"]:
                return
            self._add_decision(con, case["id"], decision, rescore=False)
            con.execute("UPDATE moderation_cases SET status=? WHERE id=?", (status, case["id"]))

    def requeue_dead_jobs(self) -> int:
        """Đưa mọi job dead về hàng chờ, đếm lại lần thử từ đầu. last_error giữ để tra cứu."""
        with self._transaction(write=True) as con:
            return con.execute("UPDATE jobs SET status='pending', attempts=0, next_attempt_at=? "
                               "WHERE status='dead'", (self.clock(),)).rowcount

    def job_counts(self) -> dict:
        with self._transaction(write=False) as con:
            rows = dict(tuple(r) for r in con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status"))
        return {"pending": rows.get("pending", 0) + rows.get("processing", 0), "dead": rows.get("dead", 0)}

    def reviewed_cases(self, after: int, limit: int) -> list[dict]:
        """Review có id > after, kèm quyết định máy đang hiệu lực lúc moderator duyệt."""
        sql = ("SELECT r.id AS review_id, c.id AS case_id, c.text, r.label, r.action, r.moderator_id, "
               "r.created_at AS reviewed_at, d.action AS machine_action, d.label AS machine_label, "
               "d.degraded AS machine_degraded, d.p_toxic AS machine_p_toxic "
               "FROM reviews r JOIN moderation_cases c ON c.id = r.case_id "
               "JOIN decisions d ON d.id = (SELECT MAX(id) FROM decisions "
               "WHERE case_id = c.id AND created_at <= r.created_at) "
               "WHERE r.id > ? AND c.redacted_at IS NULL AND NOT EXISTS (SELECT 1 FROM appeals a WHERE a.case_id = c.id "
               "AND a.status = 'overturned') ORDER BY r.id LIMIT ?")
        with self._transaction(write=False) as con:
            return [{**dict(r), "machine_degraded": bool(r["machine_degraded"])}
                    for r in con.execute(sql, (after, limit))]

    # --- báo cáo của người dùng, mẫu prevalence, proactive ------------------------
    def add_report(self, case_id: int, reason: str, reporter_id: str, *, reopen_threshold: int) -> dict | None:
        """Ghi báo cáo gắn với reporter_id; case đang closed chỉ mở lại khi đủ reopen_threshold người báo cáo độc lập."""
        with self._transaction(write=True) as con:
            row = con.execute("SELECT status, redacted_at FROM moderation_cases WHERE id=?", (case_id,)).fetchone()
            if row is None:
                return None
            if con.execute("SELECT 1 FROM user_reports WHERE case_id=? AND reporter_id=?",
                           (case_id, reporter_id)).fetchone():
                raise DuplicateReport("người dùng đã báo cáo case này")
            con.execute("INSERT INTO user_reports (case_id, reporter_id, reason, created_at) VALUES (?, ?, ?, ?)",
                        (case_id, reporter_id, reason if row["redacted_at"] is None else REDACTED_TEXT, self.clock()))
            reporters = con.execute("SELECT COUNT(DISTINCT reporter_id) FROM user_reports WHERE case_id=?",
                                    (case_id,)).fetchone()[0]
            reopen = row["status"] == "closed" and row["redacted_at"] is None and reporters >= reopen_threshold
            status = "open" if reopen else row["status"]
            if status != row["status"]:
                con.execute("UPDATE moderation_cases SET status=? WHERE id=?", (status, case_id))
            return {"case_id": case_id, "status": status, "report_count": reporters}

    def all_case_ids(self) -> list[int]:
        with self._transaction(write=False) as con:
            return [r[0] for r in con.execute("SELECT id FROM moderation_cases WHERE redacted_at IS NULL ORDER BY id")]

    def case_texts(self, ids: list[int]) -> list[dict]:
        if not ids:
            return []
        by_id: dict[int, dict] = {}
        with self._transaction(write=False) as con:
            for start in range(0, len(ids), SQLITE_MAX_VARS):
                chunk = ids[start:start + SQLITE_MAX_VARS]
                marks = ",".join("?" for _ in chunk)
                for row in con.execute(
                    f"SELECT id AS case_id, text FROM moderation_cases WHERE id IN ({marks})",
                    tuple(chunk),
                ):
                    by_id[row["case_id"]] = dict(row)
        return [by_id[i] for i in ids if i in by_id]

    def redact_closed_cases(self, older_than_days: float, dry_run: bool = False) -> dict:
        """Thay text của case đã đóng (closed/resolved, không còn kháng nghị mở) quá older_than_days ngày
        bằng [REDACTED] và ghi redacted_at; giữ nguyên text_sha256, decisions và reviews."""
        if isinstance(older_than_days, bool) or not isinstance(older_than_days, (int, float)) \
                or not math.isfinite(older_than_days) or older_than_days <= 0:
            raise ValueError("older_than_days phải là số hữu hạn > 0")
        where = (
            "status IN ('closed', 'resolved') "
            "AND redacted_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM appeals a WHERE a.case_id = moderation_cases.id AND a.status = 'open') "
            "AND COALESCE("
            "  (SELECT MAX(resolved_at) FROM appeals a WHERE a.case_id = moderation_cases.id AND a.resolved_at IS NOT NULL),"
            "  (SELECT MAX(created_at) FROM reviews r WHERE r.case_id = moderation_cases.id),"
            "  (SELECT MAX(created_at) FROM decisions d WHERE d.case_id = moderation_cases.id),"
            "  moderation_cases.created_at"
            ") < ?"
        )
        if dry_run:
            with self._transaction(write=False) as con:
                now = float(self.clock())
                cutoff = now - float(older_than_days) * 86400.0
                matched = con.execute(f"SELECT COUNT(*) FROM moderation_cases WHERE {where}", (cutoff,)).fetchone()[0]
            return {"matched": matched, "redacted": 0, "dry_run": True, "cutoff": cutoff}
        with self._transaction(write=True) as con:
            con.execute("PRAGMA secure_delete=ON")  # ghi đè nội dung cũ, không để lại trong trang trống
            now = float(self.clock())
            cutoff = now - float(older_than_days) * 86400.0
            for table in ("user_reports", "appeals"):  # văn bản tự do người dùng gửi cho case sắp che
                con.execute(f"UPDATE {table} SET reason = ? WHERE case_id IN "
                            f"(SELECT id FROM moderation_cases WHERE {where})", (REDACTED_TEXT, cutoff))
            cur = con.execute(f"UPDATE moderation_cases SET text = ?, redacted_at = ? WHERE {where}",
                              (REDACTED_TEXT, now, cutoff))
            redacted = cur.rowcount
        with self._connect() as con:  # đẩy WAL vào file chính rồi cắt, để bản cũ không còn trong -wal
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {"matched": redacted, "redacted": redacted, "dry_run": False, "cutoff": cutoff}

    def proactive_counts(self) -> tuple[int, int, int]:
        """(case moderator đã hạn chế, trong đó máy hạn chế ngay từ quyết định đầu, tổng báo cáo)."""
        with self._transaction(write=False) as con:
            restricted, found = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(d.action != 'ALLOW'), 0) FROM reviews r "
                "JOIN decisions d ON d.id = (SELECT MIN(id) FROM decisions WHERE case_id = r.case_id) "
                "WHERE r.action != 'ALLOW' AND NOT EXISTS (SELECT 1 FROM appeals a "
                "WHERE a.case_id = r.case_id AND a.status = 'overturned')").fetchone()
            return restricted, found, con.execute("SELECT COUNT(*) FROM user_reports").fetchone()[0]

    def metric_counts(self) -> dict:
        """Chỉ số đếm, đọc trong một giao dịch để nhất quán với nhau."""
        with self._transaction(write=False) as con:
            def grouped(sql: str) -> list[tuple]:
                return [tuple(r) for r in con.execute(sql)]

            return {
                "decisions": {(a, bool(d)): n for a, d, n in grouped(
                    "SELECT action, degraded, COUNT(*) FROM decisions GROUP BY action, degraded")},
                "reviews": dict(grouped("SELECT action, COUNT(*) FROM reviews GROUP BY action")),
                "cases": dict(grouped("SELECT status, COUNT(*) FROM moderation_cases GROUP BY status")),
                "jobs": dict(grouped("SELECT status, COUNT(*) FROM jobs GROUP BY status")),
            }

    def list_jobs(self) -> list[dict]:
        with self._transaction(write=False) as con:
            return [dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY id")]

    def count(self, table: str) -> int:
        if table not in TABLES:
            raise ValueError(f"bảng không hợp lệ: {table}")
        with self._transaction(write=False) as con:
            return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def decision_changes(self, since: float = 0.0, limit: int = 200) -> list[dict]:
        """Đọc các case có thay đổi quyết định hiệu lực (chấm lại, duyệt tay, kháng nghị) từ mốc since."""
        sql = (
            "WITH latest AS ("
            "  SELECT c.id AS case_id, c.content_id, c.content_version, "
            "         d.action AS decision_action, d.degraded AS decision_degraded, d.created_at AS decision_at, "
            "         r.action AS review_action, r.created_at AS review_at, "
            "         a.status AS appeal_status, a.resolved_at AS appeal_at "
            "  FROM moderation_cases c "
            "  JOIN decisions d ON d.id = (SELECT MAX(id) FROM decisions WHERE case_id = c.id) "
            "  LEFT JOIN reviews r ON r.case_id = c.id "
            "  LEFT JOIN appeals a ON a.case_id = c.id "
            "), "
            "effective AS ("
            "  SELECT case_id, content_id, content_version, "
            "         CASE WHEN appeal_status = 'overturned' THEN 'ALLOW' "
            "              WHEN review_action IS NOT NULL THEN review_action "
            "              ELSE decision_action END AS final_action, "
            "         decision_degraded AS degraded, "
            "         MAX(decision_at, COALESCE(review_at, 0.0), COALESCE(appeal_at, 0.0)) AS updated_at "
            "  FROM latest"
            ") "
            "SELECT * FROM effective WHERE updated_at >= ? ORDER BY updated_at ASC, case_id ASC LIMIT ?"
        )
        with self._transaction(write=False) as con:
            return [{**dict(r), "degraded": bool(r["degraded"])}
                    for r in con.execute(sql, (float(since), int(limit)))]
