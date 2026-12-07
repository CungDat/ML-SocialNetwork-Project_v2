"""Outbox bền bằng SQLite cho bộ ghép Moderation -> Live Feed (H1).

WAL, PRAGMA user_version=1, giao dịch BEGIN IMMEDIATE. Không lưu nội dung văn bản ở feed;
văn bản chỉ tạm nằm trong outbox khi đang chờ moderation và được xóa ngay sau khi moderation xong.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts_state (
    post_id TEXT PRIMARY KEY,
    author_id TEXT NOT NULL,
    topic TEXT,
    created_at INTEGER NOT NULL,
    latest_version INTEGER NOT NULL,
    synced_version INTEGER NOT NULL DEFAULT 0,
    last_action TEXT
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('submit_post', 'sync_action')),
    post_id TEXT NOT NULL,
    content_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'done')),
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_cursor (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_outbox_status ON outbox(status, id);
"""


class GatewayStoreError(RuntimeError):
    pass


class GatewayStore:
    def __init__(self, path: Path | str, busy_timeout_s: float = 10.0):
        self.path = Path(path)
        self._timeout = busy_timeout_s
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                version = con.execute("PRAGMA user_version").fetchone()[0]
                has_tables = con.execute("SELECT 1 FROM sqlite_master WHERE name='outbox'").fetchone()
                if has_tables and version != SCHEMA_VERSION:
                    raise GatewayStoreError(f"DB {self.path} schema v{version} != {SCHEMA_VERSION}")
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(SCHEMA)
                con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except (OSError, sqlite3.Error) as e:
            raise GatewayStoreError(f"Không mở được DB gateway {self.path}: {e}") from e

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=self._timeout, isolation_level=None)
        try:
            con.row_factory = sqlite3.Row
            yield con
        finally:
            con.close()

    @contextmanager
    def _transaction(self, write: bool):
        try:
            with self._connect() as con:
                con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield con
                con.execute("COMMIT")
        except sqlite3.Error as e:
            raise GatewayStoreError(str(e)) from e

    def upsert_post_and_enqueue(self, post_id: str, author_id: str, topic: str | None,
                                created_at: int, content_version: int, payload: dict) -> int:
        now = time.time()
        with self._transaction(write=True) as con:
            con.execute(
                "INSERT INTO posts_state (post_id, author_id, topic, created_at, latest_version, synced_version, last_action) "
                "VALUES (?, ?, ?, ?, ?, 0, NULL) "
                "ON CONFLICT(post_id) DO UPDATE SET "
                "  latest_version = MAX(posts_state.latest_version, excluded.latest_version), "
                "  topic = COALESCE(excluded.topic, posts_state.topic)",
                (post_id, author_id, topic, int(created_at), int(content_version)),
            )
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, created_at, updated_at) "
                "VALUES ('submit_post', ?, ?, ?, 'pending', ?, ?)",
                (post_id, int(content_version), json.dumps(payload, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def enqueue_sync_action(self, post_id: str, content_version: int, action: str) -> int | None:
        now = time.time()
        with self._transaction(write=True) as con:
            row = con.execute("SELECT * FROM posts_state WHERE post_id=?", (post_id,)).fetchone()
            if row is None:
                return None
            if int(content_version) < int(row["latest_version"]):
                return None
            if row["last_action"] == action and int(row["synced_version"]) >= int(content_version):
                return None
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, created_at, updated_at) "
                "VALUES ('sync_action', ?, ?, ?, 'pending', ?, ?)",
                (post_id, int(content_version), json.dumps({"action": action}, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def list_pending(self, limit: int = 100) -> list[dict]:
        with self._transaction(write=False) as con:
            rows = con.execute(
                "SELECT * FROM outbox WHERE status='pending' ORDER BY id ASC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["payload"] = json.loads(item.pop("payload_json"))
                out.append(item)
            return out

    def update_job_payload(self, job_id: int, payload: dict) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET payload_json=?, updated_at=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False), time.time(), int(job_id)),
            )

    def mark_done(self, job_id: int, post_id: str, content_version: int, action: str) -> None:
        now = time.time()
        with self._transaction(write=True) as con:
            # Xóa văn bản tạm khỏi outbox khi hoàn tất
            con.execute(
                "UPDATE outbox SET status='done', payload_json='{}', last_error=NULL, updated_at=? WHERE id=?",
                (now, int(job_id)),
            )
            con.execute(
                "UPDATE posts_state SET synced_version = MAX(synced_version, ?), last_action = ? "
                "WHERE post_id = ? AND latest_version <= ?",
                (int(content_version), action, post_id, int(content_version)),
            )

    def mark_failed(self, job_id: int, error: str) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET attempts = attempts + 1, last_error = ?, updated_at = ? WHERE id = ?",
                (str(error)[:200], time.time(), int(job_id)),
            )

    def pending_count(self) -> int:
        with self._transaction(write=False) as con:
            return int(con.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])

    def get_cursor(self, key: str, default: str = "0.0") -> str:
        with self._transaction(write=False) as con:
            row = con.execute("SELECT value FROM sync_cursor WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_cursor(self, key: str, value: str) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "INSERT INTO sync_cursor (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
