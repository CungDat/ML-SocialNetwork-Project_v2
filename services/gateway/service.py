"""Logic bộ ghép: bài mới/sửa đi qua /moderate rồi mới vào Live Feed; đồng bộ review/kháng nghị/chấm lại (H1)."""
from __future__ import annotations

import logging
import threading

import httpx

from services.gateway.outbox import GatewayStore

log = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    pass


class GatewayService:
    def __init__(self, store: GatewayStore, mod_http, feed_http,
                 mod_backend_token: str = "", mod_moderator_token: str = "",
                 feed_api_token: str = ""):
        self.store = store
        self._mod = mod_http
        self._feed = feed_http
        self._mod_bk_headers = {"Authorization": f"Bearer {mod_backend_token}"} if mod_backend_token else {}
        self._mod_adm_headers = {"Authorization": f"Bearer {mod_moderator_token}"} if mod_moderator_token else {}
        self._feed_headers = {"Authorization": f"Bearer {feed_api_token}"} if feed_api_token else {}
        self._lock = threading.Lock()

    def health(self) -> dict:
        return {
            "status": "ok",
            "pending_outbox": self.store.pending_count(),
        }

    def _hide_post_in_feed(self, post_id: str) -> None:
        """Fail-closed: khi bài đang sửa chờ kiểm duyệt lại, đặt moderation_action=None để ẩn ngay."""
        try:
            self._feed.request(
                "PATCH", f"/posts/{post_id}/moderation",
                json={"moderation_action": None},
                headers=self._feed_headers,
            )
        except Exception as e:
            log.warning("Không ẩn ngay được bài %s bên feed (sẽ thử lại): %s", post_id, type(e).__name__)

    def submit_post(self, post_id: str, author_id: str, text: str, created_at: int,
                    topic: str | None = None, content_version: int = 1,
                    is_new_account: bool = False) -> dict:
        if content_version > 1:
            self._hide_post_in_feed(post_id)

        payload = {
            "author_id": author_id,
            "text": text,
            "topic": topic,
            "created_at": int(created_at),
            "is_new_account": bool(is_new_account),
            "moderated_action": None,
            "case_id": None,
        }
        job_id = self.store.upsert_post_and_enqueue(
            post_id, author_id, topic, created_at, content_version, payload
        )
        ok, info = self._process_job_by_id(job_id)
        if ok:
            return {
                "post_id": post_id,
                "content_version": content_version,
                "status": "synced",
                "moderation_action": info.get("action"),
                "case_id": info.get("case_id"),
            }
        return {
            "post_id": post_id,
            "content_version": content_version,
            "status": "pending_sync",
            "moderation_action": None,
            "case_id": info.get("case_id"),
        }

    def _process_job_by_id(self, job_id: int) -> tuple[bool, dict]:
        with self._lock:
            for job in self.store.list_pending(limit=200):
                if job["id"] == job_id:
                    return self._execute_job(job)
        return True, {}

    def _execute_job(self, job: dict) -> tuple[bool, dict]:
        kind = job["kind"]
        pid = job["post_id"]
        ver = int(job["content_version"])
        payload = dict(job["payload"])
        try:
            if kind == "submit_post":
                action = payload.get("moderated_action")
                case_id = payload.get("case_id")
                if action is None:
                    r_mod = self._mod.request(
                        "POST", "/moderate",
                        json={
                            "content_id": pid,
                            "text": payload["text"],
                            "content_version": ver,
                            "is_new_account": bool(payload.get("is_new_account", False)),
                            "author_id": payload["author_id"],
                        },
                        headers=self._mod_bk_headers,
                    )
                    if r_mod.status_code >= 400:
                        raise GatewayError(f"moderation HTTP {r_mod.status_code}")
                    m_data = r_mod.json()
                    action = m_data.get("final_action") or m_data["action"]
                    case_id = m_data.get("case_id")
                    # Xóa văn bản khỏi payload outbox ngay khi đã kiểm duyệt xong
                    payload["text"] = ""
                    payload["moderated_action"] = action
                    payload["case_id"] = case_id
                    self.store.update_job_payload(job["id"], payload)

                # Tạo hoặc cập nhật bài bên feed — tuyệt đối KHÔNG gửi text
                if ver == 1:
                    r_feed = self._feed.request(
                        "POST", "/posts",
                        json={
                            "post_id": pid,
                            "author_id": payload["author_id"],
                            "topic": payload.get("topic"),
                            "created_at": int(payload["created_at"]),
                            "moderation_action": action,
                        },
                        headers=self._feed_headers,
                    )
                    if r_feed.status_code >= 400:
                        raise GatewayError(f"feed POST /posts HTTP {r_feed.status_code}")
                    # Nếu bài đã tồn tại (idempotent retry), đảm bảo moderation_action được cập nhật
                    if not r_feed.json().get("created", True):
                        r_patch = self._feed.request(
                            "PATCH", f"/posts/{pid}/moderation",
                            json={"moderation_action": action},
                            headers=self._feed_headers,
                        )
                        if r_patch.status_code >= 400:
                            raise GatewayError(f"feed PATCH HTTP {r_patch.status_code}")
                else:
                    r_patch = self._feed.request(
                        "PATCH", f"/posts/{pid}/moderation",
                        json={"moderation_action": action},
                        headers=self._feed_headers,
                    )
                    if r_patch.status_code == 404:
                        r_create = self._feed.request(
                            "POST", "/posts",
                            json={
                                "post_id": pid,
                                "author_id": payload["author_id"],
                                "topic": payload.get("topic"),
                                "created_at": int(payload["created_at"]),
                                "moderation_action": action,
                            },
                            headers=self._feed_headers,
                        )
                        if r_create.status_code >= 400:
                            raise GatewayError(f"feed POST /posts HTTP {r_create.status_code}")
                    elif r_patch.status_code >= 400:
                        raise GatewayError(f"feed PATCH HTTP {r_patch.status_code}")

                self.store.mark_done(job["id"], pid, ver, action)
                return True, {"action": action, "case_id": case_id}

            if kind == "sync_action":
                action = payload["action"]
                r_patch = self._feed.request(
                    "PATCH", f"/posts/{pid}/moderation",
                    json={"moderation_action": action},
                    headers=self._feed_headers,
                )
                if r_patch.status_code >= 400:
                    raise GatewayError(f"feed PATCH HTTP {r_patch.status_code}")
                self.store.mark_done(job["id"], pid, ver, action)
                return True, {"action": action}

            raise GatewayError(f"kind không hỗ trợ: {kind}")
        except (httpx.HTTPError, OSError, GatewayError) as e:
            self.store.mark_failed(job["id"], f"{type(e).__name__}: {e}")
            return False, {"case_id": payload.get("case_id")}

    def sync_moderation_changes(self) -> dict:
        """Đọc GET /changes từ moderation và đồng bộ hành động mới sang feed qua outbox."""
        if not self._mod_adm_headers:
            return {"synced": 0, "enqueued": 0}
        since = float(self.store.get_cursor("mod_changes_since", "0.0"))
        try:
            r = self._mod.request(
                "GET", "/changes",
                params={"since": since, "limit": 200},
                headers=self._mod_adm_headers,
            )
            if r.status_code >= 400:
                log.warning("GET /changes trả mã %d", r.status_code)
                return {"synced": 0, "enqueued": 0}
            body = r.json()
        except (httpx.HTTPError, OSError) as e:
            log.warning("Không gọi được GET /changes: %s", type(e).__name__)
            return {"synced": 0, "enqueued": 0}

        enqueued = 0
        for item in body.get("items", []):
            jid = self.store.enqueue_sync_action(
                item["content_id"], int(item["content_version"]), item["final_action"]
            )
            if jid is not None:
                enqueued += 1
        next_since = body.get("next_since", since)
        self.store.set_cursor("mod_changes_since", str(next_since))
        flushed = self.flush_outbox()
        return {"enqueued": enqueued, "synced": flushed["done"]}

    def flush_outbox(self) -> dict:
        done = 0
        failed = 0
        with self._lock:
            for job in self.store.list_pending(limit=200):
                ok, _ = self._execute_job(job)
                if ok:
                    done += 1
                else:
                    failed += 1
        return {"done": done, "failed": failed}

    def flush(self) -> dict:
        out = self.flush_outbox()
        changes = self.sync_moderation_changes()
        return {"outbox": out, "changes": changes, "pending": self.store.pending_count()}

    def run_forever(self, stop: threading.Event, interval_s: float = 2.0) -> None:
        while not stop.wait(interval_s):
            try:
                self.flush()
            except Exception as e:
                log.warning("Gateway worker lỗi: %s", type(e).__name__)
