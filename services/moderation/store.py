"""Lưu trữ SQLite. decisions và reviews chỉ được thêm (trigger chặn sửa/xóa).

Mỗi thao tác mở một kết nối riêng nên dùng được từ nhiều luồng. Mọi lỗi SQLite ra ngoài thành StoreError.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

TABLES = ("moderation_cases", "decisions", "reviews", "model_versions", "rulesets", "jobs")

SCHEMA = """
CREATE TABLE IF NOT EXISTS moderation_cases (
    id INTEGER PRIMARY KEY,
    content_id TEXT NOT NULL,
    content_version INTEGER NOT NULL,
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('closed', 'open', 'resolved')),
    created_at REAL NOT NULL,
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
    last_error TEXT
);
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


class CaseNotOpen(RuntimeError):
    """Case không ở trạng thái open (chưa từng vào hàng đợi hoặc đã có người duyệt) (API: 409)."""


class Store:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time, busy_timeout_s: float = 10.0):
        self.path, self.clock, self._timeout = Path(path), clock, busy_timeout_s
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(SCHEMA)
        except (OSError, sqlite3.Error) as e:
            raise StoreError(f"Không mở được DB {self.path}: {e}") from e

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
        case["decisions"] = []
        for d in con.execute("SELECT * FROM decisions WHERE case_id=? ORDER BY id", (case["id"],)):
            d = dict(d)
            d["trace"] = json.loads(d.pop("trace_json"))
            d["degraded"] = bool(d["degraded"])
            case["decisions"].append(d)
        review = con.execute("SELECT * FROM reviews WHERE case_id=?", (case["id"],)).fetchone()
        case["review"] = dict(review) if review else None
        return case

    def find_case(self, content_id: str, content_version: int) -> dict | None:
        with self._transaction(write=False) as con:
            return self._case(con, "content_id=? AND content_version=?", (content_id, content_version))

    def get_case(self, case_id: int) -> dict | None:
        with self._transaction(write=False) as con:
            return self._case(con, "id=?", (case_id,))

    def insert_case(self, content_id: str, content_version: int, text: str, text_sha256: str, status: str,
                    decision: dict, rescore: bool) -> tuple[dict, bool]:
        """Ghi case + quyết định (+ job chấm lại) trong một giao dịch. Khóa đã có -> trả case cũ, False."""
        key = ("content_id=? AND content_version=?", (content_id, content_version))
        with self._transaction(write=True) as con:
            existing = self._case(con, *key)
            if existing:
                return existing, False
            now = self.clock()
            case_id = con.execute(
                "INSERT INTO moderation_cases (content_id, content_version, text, text_sha256, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)", (content_id, content_version, text, text_sha256, status, now)).lastrowid
            con.execute(
                "INSERT INTO decisions (case_id, action, label, zone, p_toxic, degraded, trace_json, "
                "model_version_id, ruleset_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (case_id, decision["action"], decision["label"], decision["zone"], decision["p_toxic"],
                 int(decision["degraded"]), json.dumps(decision["trace"], ensure_ascii=False, allow_nan=False),
                 decision["model_version_id"], decision["ruleset_sha256"], now))
            if rescore:
                con.execute("INSERT INTO jobs (case_id, kind, status, next_attempt_at) "
                            "VALUES (?, 'rescore', 'pending', ?)", (case_id, now))
            return self._case(con, *key), True

    def open_cases(self) -> list[dict]:
        """Case đang chờ duyệt kèm quyết định máy mới nhất."""
        sql = ("SELECT c.id AS case_id, c.content_id, c.content_version, c.text, c.created_at, "
               "d.action, d.label, d.zone, d.p_toxic, d.degraded "
               "FROM moderation_cases c JOIN decisions d "
               "ON d.id = (SELECT MAX(id) FROM decisions WHERE case_id = c.id) "
               "WHERE c.status = 'open'")
        with self._transaction(write=False) as con:
            return [{**dict(r), "degraded": bool(r["degraded"])} for r in con.execute(sql)]

    def add_review(self, case_id: int, moderator_id: str, action: str, label: str, reason: str) -> dict | None:
        """Ghi review và đóng case trong một giao dịch. Không có case -> None; case không open -> CaseNotOpen."""
        with self._transaction(write=True) as con:
            row = con.execute("SELECT status FROM moderation_cases WHERE id=?", (case_id,)).fetchone()
            if row is None:
                return None
            if row["status"] != "open":
                raise CaseNotOpen(f"case {case_id} đang ở trạng thái {row['status']}")
            con.execute("INSERT INTO reviews (case_id, moderator_id, action, label, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (case_id, moderator_id, action, label, reason, self.clock()))
            con.execute("UPDATE moderation_cases SET status='resolved' WHERE id=?", (case_id,))
            return self._case(con, "id=?", (case_id,))

    def list_jobs(self) -> list[dict]:
        with self._transaction(write=False) as con:
            return [dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY id")]

    def count(self, table: str) -> int:
        if table not in TABLES:
            raise ValueError(f"bảng không hợp lệ: {table}")
        with self._transaction(write=False) as con:
            return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
