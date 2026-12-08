"""Outbox bền bằng SQLite cho bộ ghép Moderation -> Live Feed (H1 + Review 5 #1-#5).

WAL, PRAGMA user_version=1, giao dịch BEGIN IMMEDIATE. Không lưu nội dung văn bản ở feed;
văn bản chỉ tạm nằm trong outbox khi đang chờ moderation và bị xóa ngay khi hoàn tất, bị thay thế hoặc lỗi 4xx.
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
    last_action TEXT,
    desired_action TEXT,
    deleted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('submit_post', 'sync_action', 'delete_post', 'delete_author')),
    post_id TEXT NOT NULL,
    content_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'done', 'superseded', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0.0,
    last_error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_cursor (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_outbox_status_next ON outbox(status, next_attempt_at, id);
CREATE INDEX IF NOT EXISTS ix_outbox_post ON outbox(post_id, status);
CREATE INDEX IF NOT EXISTS ix_posts_author ON posts_state(author_id);
"""


class GatewayStoreError(RuntimeError):
    pass


class StaleVersionError(ValueError):
    """Phiên bản bài gửi lên cũ hơn phiên bản mới nhất đã nhận (API: 409)."""


class PostDeletedError(ValueError):
    """Bài đã bị xóa nên không thể tạo lại hoặc cập nhật (API: 409)."""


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

    @staticmethod
    def _row_to_job(row) -> dict:
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def get_post_state(self, post_id: str) -> dict | None:
        with self._transaction(write=False) as con:
            row = con.execute("SELECT * FROM posts_state WHERE post_id=?", (post_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_job(self, job_id: int) -> dict | None:
        with self._transaction(write=False) as con:
            row = con.execute("SELECT * FROM outbox WHERE id=?", (int(job_id),)).fetchone()
            return self._row_to_job(row) if row is not None else None

    def upsert_post_and_enqueue(self, post_id: str, author_id: str, topic: str | None,
                                created_at: int, content_version: int, payload: dict) -> int:
        now = time.time()
        ver = int(content_version)
        with self._transaction(write=True) as con:
            existing = con.execute("SELECT * FROM posts_state WHERE post_id=?", (post_id,)).fetchone()
            if existing is not None:
                if int(existing["deleted"]):
                    raise PostDeletedError(f"bài {post_id} đã bị xóa")
                if ver < int(existing["latest_version"]):
                    raise StaleVersionError(
                        f"content_version {ver} cũ hơn phiên bản hiện tại {existing['latest_version']}"
                    )
                # Hủy các việc submit_post/sync_action cũ hơn và xóa văn bản tạm
                con.execute(
                    "UPDATE outbox SET status='superseded', payload_json='{}', updated_at=? "
                    "WHERE post_id=? AND status='pending' AND kind IN ('submit_post', 'sync_action') "
                    "AND content_version < ?",
                    (now, post_id, ver),
                )
            con.execute(
                "INSERT INTO posts_state (post_id, author_id, topic, created_at, latest_version, "
                "synced_version, last_action, desired_action, deleted) "
                "VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, 0) "
                "ON CONFLICT(post_id) DO UPDATE SET "
                "  latest_version = MAX(posts_state.latest_version, excluded.latest_version), "
                "  topic = COALESCE(excluded.topic, posts_state.topic), "
                "  desired_action = CASE WHEN excluded.latest_version > posts_state.latest_version "
                "                        THEN NULL ELSE posts_state.desired_action END",
                (post_id, author_id, topic, int(created_at), ver),
            )
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, next_attempt_at, "
                "created_at, updated_at) VALUES ('submit_post', ?, ?, ?, 'pending', 0.0, ?, ?)",
                (post_id, ver, json.dumps(payload, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def enqueue_sync_action(self, post_id: str, content_version: int, action: str) -> int | None:
        now = time.time()
        ver = int(content_version)
        with self._transaction(write=True) as con:
            row = con.execute("SELECT * FROM posts_state WHERE post_id=?", (post_id,)).fetchone()
            if row is None or int(row["deleted"]) or ver < int(row["latest_version"]):
                return None
            # So với trạng thái mong muốn mới nhất (kể cả việc đang chờ) để không mất quyết định và không phình outbox
            has_pending_same = con.execute(
                "SELECT 1 FROM outbox WHERE post_id=? AND kind='sync_action' AND status='pending' "
                "AND content_version=? AND payload_json=?",
                (post_id, ver, json.dumps({"action": action}, ensure_ascii=False)),
            ).fetchone() is not None
            if has_pending_same:
                return None
            has_pending_any = con.execute(
                "SELECT 1 FROM outbox WHERE post_id=? AND kind='sync_action' AND status='pending'",
                (post_id,),
            ).fetchone() is not None
            if (not has_pending_any and row["desired_action"] == action
                    and row["last_action"] == action and int(row["synced_version"]) >= ver):
                return None
            # Mỗi bài chỉ giữ đúng 1 việc sync_action đang chờ mới nhất
            con.execute(
                "UPDATE outbox SET status='superseded', payload_json='{}', updated_at=? "
                "WHERE post_id=? AND kind='sync_action' AND status='pending'",
                (now, post_id),
            )
            con.execute(
                "UPDATE posts_state SET desired_action=? WHERE post_id=?",
                (action, post_id),
            )
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, next_attempt_at, "
                "created_at, updated_at) VALUES ('sync_action', ?, ?, ?, 'pending', 0.0, ?, ?)",
                (post_id, ver, json.dumps({"action": action}, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def enqueue_delete_post(self, post_id: str) -> int:
        now = time.time()
        with self._transaction(write=True) as con:
            con.execute("PRAGMA secure_delete=ON")
            con.execute(
                "UPDATE outbox SET status='superseded', payload_json='{}', updated_at=? "
                "WHERE post_id=? AND status='pending' AND kind IN ('submit_post', 'sync_action')",
                (now, post_id),
            )
            con.execute(
                "INSERT INTO posts_state (post_id, author_id, topic, created_at, latest_version, "
                "synced_version, last_action, desired_action, deleted) "
                "VALUES (?, '__deleted__', NULL, 0, 0, 0, NULL, NULL, 1) "
                "ON CONFLICT(post_id) DO UPDATE SET deleted=1, desired_action=NULL",
                (post_id,),
            )
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, next_attempt_at, "
                "created_at, updated_at) VALUES ('delete_post', ?, 0, '{}', 'pending', 0.0, ?, ?)",
                (post_id, now, now),
            )
            return int(cur.lastrowid)

    def enqueue_delete_author(self, author_id: str) -> int:
        now = time.time()
        with self._transaction(write=True) as con:
            con.execute("PRAGMA secure_delete=ON")
            post_ids = [
                r["post_id"] for r in con.execute("SELECT post_id FROM posts_state WHERE author_id=?", (author_id,))
            ]
            for pid in post_ids:
                con.execute(
                    "UPDATE outbox SET status='superseded', payload_json='{}', updated_at=? "
                    "WHERE post_id=? AND status='pending' AND kind IN ('submit_post', 'sync_action')",
                    (now, pid),
                )
            con.execute(
                "UPDATE posts_state SET deleted=1, desired_action=NULL WHERE author_id=?",
                (author_id,),
            )
            cur = con.execute(
                "INSERT INTO outbox (kind, post_id, content_version, payload_json, status, next_attempt_at, "
                "created_at, updated_at) VALUES ('delete_author', ?, 0, '{}', 'pending', 0.0, ?, ?)",
                (author_id, now, now),
            )
            return int(cur.lastrowid)

    def list_pending(self, limit: int = 200, ignore_backoff: bool = False) -> list[dict]:
        now = time.time()
        with self._transaction(write=False) as con:
            if ignore_backoff:
                rows = con.execute(
                    "SELECT * FROM outbox WHERE status='pending' ORDER BY id ASC LIMIT ?", (int(limit),)
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM outbox WHERE status='pending' AND next_attempt_at <= ? "
                    "ORDER BY next_attempt_at ASC, id ASC LIMIT ?",
                    (now, int(limit)),
                ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def update_job_payload(self, job_id: int, payload: dict) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET payload_json=?, updated_at=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False), time.time(), int(job_id)),
            )

    def mark_done(self, job_id: int, post_id: str, content_version: int, action: str | None) -> None:
        now = time.time()
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET status='done', payload_json='{}', last_error=NULL, updated_at=? WHERE id=?",
                (now, int(job_id)),
            )
            if action is not None:
                con.execute(
                    "UPDATE posts_state SET synced_version = MAX(synced_version, ?), "
                    "last_action = ?, desired_action = COALESCE(desired_action, ?) "
                    "WHERE post_id = ? AND latest_version <= ? AND deleted = 0",
                    (int(content_version), action, action, post_id, int(content_version)),
                )

    def mark_superseded(self, job_id: int) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET status='superseded', payload_json='{}', updated_at=? WHERE id=?",
                (time.time(), int(job_id)),
            )

    def mark_permanent_failed(self, job_id: int, error: str) -> None:
        """Lỗi vĩnh viễn (4xx trừ 408/429): đánh dấu failed và xóa sạch văn bản tạm."""
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET status='failed', payload_json='{}', attempts = attempts + 1, "
                "last_error = ?, updated_at = ? WHERE id = ?",
                (str(error)[:200], time.time(), int(job_id)),
            )

    def mark_retryable_failed(self, job_id: int, error: str, attempts: int,
                              max_delay_s: float = 60.0) -> None:
        """Lỗi tạm thời (mạng, 401/403 cấu hình, 408, 429, 5xx): đặt backoff có trần max_delay_s."""
        now = time.time()
        delay = min(float(max_delay_s), float(2 ** min(int(attempts) + 1, 6)))
        with self._transaction(write=True) as con:
            con.execute(
                "UPDATE outbox SET attempts = attempts + 1, next_attempt_at = ?, "
                "last_error = ?, updated_at = ? WHERE id = ?",
                (now + delay, str(error)[:200], now, int(job_id)),
            )

    def retrying_count(self) -> int:
        with self._transaction(write=False) as con:
            return int(con.execute("SELECT COUNT(*) FROM outbox WHERE status='pending' AND attempts > 0").fetchone()[0])

    def pending_count(self) -> int:
        with self._transaction(write=False) as con:
            return int(con.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])

    def failed_count(self) -> int:
        with self._transaction(write=False) as con:
            return int(con.execute("SELECT COUNT(*) FROM outbox WHERE status='failed'").fetchone()[0])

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
