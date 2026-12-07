"""Lưu trữ SQLite cho chế độ live của Recommendation Service (G1, G3, G5).

Cùng phong cách với services/moderation/store.py: WAL, PRAGMA foreign_keys=ON, schema có version,
mọi thao tác ghi trong giao dịch BEGIN IMMEDIATE. Không thêm phụ thuộc ngoài.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1
EVENT_TYPES = ("click", "like", "comment")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS friendships (
    user_a TEXT NOT NULL REFERENCES users(user_id),
    user_b TEXT NOT NULL REFERENCES users(user_id),
    created_at INTEGER NOT NULL,
    PRIMARY KEY (user_a, user_b)
);
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY,
    author_id TEXT NOT NULL REFERENCES users(user_id),
    topic TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    moderation_action TEXT,
    deleted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feed_requests (
    request_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    ranker_used TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    items_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS impressions (
    event_id TEXT PRIMARY KEY,
    request_id TEXT,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    post_id TEXT NOT NULL REFERENCES posts(post_id),
    position INTEGER,
    shown_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    request_id TEXT,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    post_id TEXT NOT NULL REFERENCES posts(post_id),
    type TEXT NOT NULL CHECK (type IN ('click', 'like', 'comment')),
    at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_posts_created ON posts(created_at);
CREATE INDEX IF NOT EXISTS ix_impressions_shown_at ON impressions(shown_at, event_id);
CREATE INDEX IF NOT EXISTS ix_events_at ON events(at, event_id);
CREATE INDEX IF NOT EXISTS ix_impressions_request ON impressions(request_id);
CREATE INDEX IF NOT EXISTS ix_events_request ON events(request_id);
"""


class StoreError(RuntimeError):
    """Lỗi đọc/ghi SQLite."""


class NotFoundError(LookupError):
    """Không tìm thấy thực thể (API: 404)."""


class LiveFeedStore:
    def __init__(self, path: Path | str, busy_timeout_s: float = 10.0):
        self.path = Path(path)
        self._timeout = busy_timeout_s
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                version = con.execute("PRAGMA user_version").fetchone()[0]
                has_tables = con.execute("SELECT 1 FROM sqlite_master WHERE name='users'").fetchone()
                if has_tables and version != SCHEMA_VERSION:
                    raise StoreError(
                        f"DB {self.path} dùng schema phiên bản {version}, không khớp {SCHEMA_VERSION}"
                    )
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(SCHEMA)
                con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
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
            con.close()

    @contextmanager
    def _transaction(self, write: bool):
        try:
            with self._connect() as con:
                con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield con
                con.execute("COMMIT")
        except sqlite3.Error as e:
            raise StoreError(str(e)) from e

    def upsert_user(self, user_id: str, now: int) -> dict:
        with self._transaction(write=True) as con:
            con.execute(
                "INSERT INTO users (user_id, created_at, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET updated_at=excluded.updated_at",
                (user_id, int(now), int(now)),
            )
            return dict(con.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone())

    def user_exists(self, user_id: str) -> bool:
        with self._transaction(write=False) as con:
            return con.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone() is not None

    def add_friendship(self, user_a: str, user_b: str, created_at: int) -> bool:
        a, b = (user_a, user_b) if user_a < user_b else (user_b, user_a)
        with self._transaction(write=True) as con:
            for uid in (a, b):
                if not con.execute("SELECT 1 FROM users WHERE user_id=?", (uid,)).fetchone():
                    raise NotFoundError(f"không tìm thấy người dùng {uid}")
            cur = con.execute(
                "INSERT OR IGNORE INTO friendships (user_a, user_b, created_at) VALUES (?, ?, ?)",
                (a, b, int(created_at)),
            )
            return cur.rowcount == 1

    def remove_friendship(self, user_a: str, user_b: str) -> bool:
        a, b = (user_a, user_b) if user_a < user_b else (user_b, user_a)
        with self._transaction(write=True) as con:
            cur = con.execute("DELETE FROM friendships WHERE user_a=? AND user_b=?", (a, b))
            return cur.rowcount == 1

    def create_post(self, post_id: str, author_id: str, topic: str, created_at: int,
                    moderation_action: str | None) -> tuple[dict, bool]:
        with self._transaction(write=True) as con:
            if not con.execute("SELECT 1 FROM users WHERE user_id=?", (author_id,)).fetchone():
                raise NotFoundError(f"không tìm thấy tác giả {author_id}")
            existing = con.execute("SELECT * FROM posts WHERE post_id=?", (post_id,)).fetchone()
            if existing is not None:
                return dict(existing), False
            con.execute(
                "INSERT INTO posts (post_id, author_id, topic, created_at, moderation_action, deleted) "
                "VALUES (?, ?, ?, ?, ?, 0)",
                (post_id, author_id, topic, int(created_at), moderation_action),
            )
            return dict(con.execute("SELECT * FROM posts WHERE post_id=?", (post_id,)).fetchone()), True

    def update_post_moderation(self, post_id: str, moderation_action: str | None) -> dict:
        with self._transaction(write=True) as con:
            row = con.execute("SELECT * FROM posts WHERE post_id=? AND deleted=0", (post_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"không tìm thấy bài viết {post_id}")
            con.execute("UPDATE posts SET moderation_action=? WHERE post_id=?", (moderation_action, post_id))
            return dict(con.execute("SELECT * FROM posts WHERE post_id=?", (post_id,)).fetchone())

    def delete_post(self, post_id: str) -> bool:
        with self._transaction(write=True) as con:
            row = con.execute("SELECT deleted FROM posts WHERE post_id=?", (post_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"không tìm thấy bài viết {post_id}")
            if row["deleted"]:
                return False
            con.execute("UPDATE posts SET deleted=1 WHERE post_id=?", (post_id,))
            return True

    def record_impression(self, event_id: str, user_id: str, post_id: str, shown_at: int,
                          request_id: str | None = None, position: int | None = None) -> bool:
        with self._transaction(write=True) as con:
            if not con.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
                raise NotFoundError(f"không tìm thấy người dùng {user_id}")
            if not con.execute("SELECT 1 FROM posts WHERE post_id=?", (post_id,)).fetchone():
                raise NotFoundError(f"không tìm thấy bài viết {post_id}")
            cur = con.execute(
                "INSERT OR IGNORE INTO impressions (event_id, request_id, user_id, post_id, position, shown_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, request_id, user_id, post_id, position, int(shown_at)),
            )
            return cur.rowcount == 1

    def record_impressions_batch(self, items: list[dict]) -> list[bool]:
        """Ghi nhiều lượt hiển thị trong một giao dịch nguyên tử, idempotent theo event_id."""
        with self._transaction(write=True) as con:
            for item in items:
                if not con.execute("SELECT 1 FROM users WHERE user_id=?", (item["user_id"],)).fetchone():
                    raise NotFoundError(f"không tìm thấy người dùng {item['user_id']}")
                if not con.execute("SELECT 1 FROM posts WHERE post_id=?", (item["post_id"],)).fetchone():
                    raise NotFoundError(f"không tìm thấy bài viết {item['post_id']}")
            recorded: list[bool] = []
            for item in items:
                cur = con.execute(
                    "INSERT OR IGNORE INTO impressions (event_id, request_id, user_id, post_id, position, shown_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (item["event_id"], item.get("request_id"), item["user_id"], item["post_id"],
                     item.get("position"), int(item["shown_at"])),
                )
                recorded.append(cur.rowcount == 1)
            return recorded

    def record_event(self, event_id: str, user_id: str, post_id: str, kind: str, at: int,
                     request_id: str | None = None) -> bool:
        if kind not in EVENT_TYPES:
            raise ValueError(f"loại sự kiện phải thuộc {list(EVENT_TYPES)}")
        with self._transaction(write=True) as con:
            if not con.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
                raise NotFoundError(f"không tìm thấy người dùng {user_id}")
            if not con.execute("SELECT 1 FROM posts WHERE post_id=?", (post_id,)).fetchone():
                raise NotFoundError(f"không tìm thấy bài viết {post_id}")
            cur = con.execute(
                "INSERT OR IGNORE INTO events (event_id, request_id, user_id, post_id, type, at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, request_id, user_id, post_id, kind, int(at)),
            )
            return cur.rowcount == 1

    def record_feed_request(self, request_id: str, user_id: str, ranker_used: str,
                            created_at: int, post_ids: list[str]) -> None:
        with self._transaction(write=True) as con:
            con.execute(
                "INSERT INTO feed_requests (request_id, user_id, ranker_used, created_at, items_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (request_id, user_id, ranker_used, int(created_at), json.dumps(post_ids, ensure_ascii=False)),
            )

    def get_feed_request(self, request_id: str) -> dict | None:
        with self._transaction(write=False) as con:
            row = con.execute("SELECT * FROM feed_requests WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["items"] = json.loads(out.pop("items_json"))
            return out

    def stats_by_ranker(self) -> dict:
        with self._transaction(write=False) as con:
            feeds = {
                r["ranker_used"]: int(r["n"])
                for r in con.execute("SELECT ranker_used, COUNT(*) AS n FROM feed_requests GROUP BY ranker_used")
            }
            imps = {
                r["ranker_used"]: int(r["n"])
                for r in con.execute(
                    "SELECT COALESCE(f.ranker_used, 'unattributed') AS ranker_used, COUNT(*) AS n "
                    "FROM impressions i LEFT JOIN feed_requests f ON f.request_id = i.request_id "
                    "GROUP BY COALESCE(f.ranker_used, 'unattributed')"
                )
            }
            clicks = {
                r["ranker_used"]: int(r["n"])
                for r in con.execute(
                    "SELECT COALESCE(f.ranker_used, 'unattributed') AS ranker_used, COUNT(*) AS n "
                    "FROM events e LEFT JOIN feed_requests f ON f.request_id = e.request_id "
                    "WHERE e.type = 'click' GROUP BY COALESCE(f.ranker_used, 'unattributed')"
                )
            }
        keys = sorted(set(feeds) | set(imps) | set(clicks))
        by_ranker = {
            k: {"feeds": feeds.get(k, 0), "impressions": imps.get(k, 0), "clicks": clicks.get(k, 0)}
            for k in keys
        }
        return {
            "by_ranker": by_ranker,
            "total_feeds": sum(feeds.values()),
            "total_impressions": sum(imps.values()),
            "total_clicks": sum(clicks.values()),
        }

    def load_all_for_replay(self) -> dict:
        """Đọc toàn bộ trạng thái trong một giao dịch đọc để dựng lại FeatureState nhất quán."""
        with self._transaction(write=False) as con:
            return {
                "users": [r["user_id"] for r in con.execute("SELECT user_id FROM users")],
                "friendships": [(r["user_a"], r["user_b"]) for r in con.execute("SELECT user_a, user_b FROM friendships")],
                "posts": [dict(r) for r in con.execute("SELECT * FROM posts ORDER BY created_at, post_id")],
                "impressions": [dict(r) for r in con.execute("SELECT * FROM impressions ORDER BY shown_at, event_id")],
                "events": [dict(r) for r in con.execute("SELECT * FROM events ORDER BY at, event_id")],
            }

    def delete_user(self, user_id: str) -> bool:
        """Xóa toàn bộ dữ liệu gắn với user_id trong một giao dịch (G5)."""
        with self._transaction(write=True) as con:
            if not con.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
                return False
            con.execute("PRAGMA secure_delete=ON")
            # Xóa sự kiện và lượt hiển thị của user hoặc trên bài do user viết
            con.execute(
                "DELETE FROM events WHERE user_id=? OR post_id IN (SELECT post_id FROM posts WHERE author_id=?)",
                (user_id, user_id),
            )
            con.execute(
                "DELETE FROM impressions WHERE user_id=? OR post_id IN (SELECT post_id FROM posts WHERE author_id=?)",
                (user_id, user_id),
            )
            con.execute("DELETE FROM feed_requests WHERE user_id=?", (user_id,))
            con.execute("DELETE FROM friendships WHERE user_a=? OR user_b=?", (user_id, user_id))
            con.execute("DELETE FROM posts WHERE author_id=?", (user_id,))
            con.execute("DELETE FROM users WHERE user_id=?", (user_id,))
        with self._connect() as con:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return True
