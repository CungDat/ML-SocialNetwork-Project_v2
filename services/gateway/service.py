"""Logic bộ ghép: bài mới/sửa đi qua /moderate rồi mới vào Live Feed; đồng bộ review/kháng nghị/chấm lại (H1 + Review 5)."""
from __future__ import annotations

import logging
import threading

import httpx

from services.gateway.outbox import GatewayStore, PostDeletedError, StaleVersionError

log = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    pass


class PermanentClientError(GatewayError):
    """Lỗi 4xx vĩnh viễn (trừ 408/429) trả về từ dịch vụ phía sau."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail


RESTRICTIVE_ACTIONS = ("REMOVE", "REVIEW", "DEMOTE")
RESTRICTIVE_MAX_BACKOFF_S = 2.0


def _is_permanent_4xx(status_code: int) -> bool:
    # 401/403 là lỗi cấu hình token -> thử lại, không bỏ mất quyết định; 408/429 là lỗi tạm.
    return 400 <= status_code < 500 and status_code not in (401, 403, 408, 429)


def _is_restrictive_job(kind: str, payload: dict) -> bool:
    if kind in ("delete_post", "delete_author"):
        return True
    if kind == "sync_action":
        return payload.get("action") in RESTRICTIVE_ACTIONS
    if kind == "submit_post":
        return bool(payload.get("needs_hide")) or payload.get("moderated_action") in RESTRICTIVE_ACTIONS
    return False


def _error_detail(resp) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return f"HTTP {resp.status_code}"


class GatewayService:
    def __init__(self, store: GatewayStore, mod_http, feed_http,
                 mod_backend_token: str = "", mod_moderator_token: str = "",
                 feed_api_token: str = "", feed_admin_token: str = ""):
        self.store = store
        self._mod = mod_http
        self._feed = feed_http
        self._mod_bk_headers = {"Authorization": f"Bearer {mod_backend_token}"} if mod_backend_token else {}
        self._mod_adm_headers = {"Authorization": f"Bearer {mod_moderator_token}"} if mod_moderator_token else {}
        self._feed_headers = {"Authorization": f"Bearer {feed_api_token}"} if feed_api_token else {}
        self._feed_adm_headers = {"Authorization": f"Bearer {feed_admin_token}"} if feed_admin_token else {}
        self._lock = threading.Lock()

    def health(self) -> dict:
        return {
            "status": "ok",
            "pending_outbox": self.store.pending_count(),
            "retrying_outbox": self.store.retrying_count(),
            "failed_outbox": self.store.failed_count(),
        }

    def submit_post(self, post_id: str, author_id: str, text: str, created_at: int,
                    topic: str | None = None, content_version: int = 1,
                    is_new_account: bool = False) -> dict:
        payload = {
            "author_id": author_id,
            "text": text,
            "topic": topic,
            "created_at": int(created_at),
            "is_new_account": bool(is_new_account),
            "needs_hide": content_version > 1,
            "moderated_action": None,
            "case_id": None,
        }
        with self._lock:
            job_id = self.store.upsert_post_and_enqueue(
                post_id, author_id, topic, created_at, content_version, payload
            )
            job = self.store.get_job(job_id)
            ok, info = self._execute_job(job) if (job is not None and job["status"] == "pending") else (True, {})
        if info.get("permanent_error") is not None:
            raise info["permanent_error"]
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

    def delete_post(self, post_id: str) -> dict:
        job_id = self.store.enqueue_delete_post(post_id)
        ok, _ = self._process_job_by_id(job_id)
        return {"post_id": post_id, "status": "deleted" if ok else "pending_delete"}

    def delete_author(self, author_id: str) -> dict:
        job_id = self.store.enqueue_delete_author(author_id)
        ok, _ = self._process_job_by_id(job_id)
        return {"author_id": author_id, "status": "deleted" if ok else "pending_delete"}

    def _process_job_by_id(self, job_id: int) -> tuple[bool, dict]:
        with self._lock:
            job = self.store.get_job(job_id)
            if job is None or job["status"] != "pending":
                return True, {}
            return self._execute_job(job)

    def _is_stale_or_deleted(self, post_id: str, content_version: int) -> bool:
        st = self.store.get_post_state(post_id)
        if st is None:
            return True
        if int(st["deleted"]):
            return True
        return int(content_version) < int(st["latest_version"])

    def _execute_job(self, job: dict) -> tuple[bool, dict]:
        kind = job["kind"]
        pid = job["post_id"]
        ver = int(job["content_version"])
        payload = dict(job["payload"])
        try:
            if kind == "delete_post":
                r_del = self._feed.request("DELETE", f"/posts/{pid}", headers=self._feed_headers)
                if r_del.status_code == 404 or r_del.status_code < 400:
                    self.store.mark_done(job["id"], pid, 0, None)
                    return True, {}
                if _is_permanent_4xx(r_del.status_code):
                    self.store.mark_permanent_failed(job["id"], f"feed DELETE HTTP {r_del.status_code}")
                    return False, {"permanent_error": PermanentClientError(r_del.status_code, _error_detail(r_del))}
                raise GatewayError(f"feed DELETE HTTP {r_del.status_code}")

            if kind == "delete_author":
                headers = self._feed_adm_headers or self._feed_headers
                r_del = self._feed.request("DELETE", f"/users/{pid}", headers=headers)
                if r_del.status_code == 404 or r_del.status_code < 400:
                    self.store.mark_done(job["id"], pid, 0, None)
                    return True, {}
                if _is_permanent_4xx(r_del.status_code):
                    self.store.mark_permanent_failed(job["id"], f"feed DELETE user HTTP {r_del.status_code}")
                    return False, {"permanent_error": PermanentClientError(r_del.status_code, _error_detail(r_del))}
                raise GatewayError(f"feed DELETE user HTTP {r_del.status_code}")

            # Trước khi chạy MỌI việc submit_post / sync_action: so version và trạng thái xóa
            if self._is_stale_or_deleted(pid, ver):
                self.store.mark_superseded(job["id"])
                return True, {}

            if kind == "submit_post":
                # Bền hóa việc ẩn bài khi sửa (version > 1): LUÔN ẩn bên feed TRƯỚC khi gọi moderation
                if payload.get("needs_hide"):
                    r_hide = self._feed.request(
                        "PATCH", f"/posts/{pid}/moderation",
                        json={"moderation_action": None},
                        headers=self._feed_headers,
                    )
                    if r_hide.status_code == 404 or r_hide.status_code < 400:
                        payload["needs_hide"] = False
                        self.store.update_job_payload(job["id"], payload)
                    elif _is_permanent_4xx(r_hide.status_code):
                        err = PermanentClientError(r_hide.status_code, _error_detail(r_hide))
                        self.store.mark_permanent_failed(job["id"], f"feed hide HTTP {r_hide.status_code}")
                        return False, {"permanent_error": err}
                    else:
                        raise GatewayError(f"feed hide HTTP {r_hide.status_code}")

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
                    if _is_permanent_4xx(r_mod.status_code):
                        err = PermanentClientError(r_mod.status_code, _error_detail(r_mod))
                        self.store.mark_permanent_failed(job["id"], f"moderation HTTP {r_mod.status_code}")
                        return False, {"permanent_error": err}
                    if r_mod.status_code >= 400:
                        raise GatewayError(f"moderation HTTP {r_mod.status_code}")
                    m_data = r_mod.json()
                    action = m_data.get("final_action") or m_data["action"]
                    case_id = m_data.get("case_id")
                    payload["text"] = ""
                    payload["moderated_action"] = action
                    payload["case_id"] = case_id
                    self.store.update_job_payload(job["id"], payload)

                # Kiểm tra lại trước khi ghi sang feed phòng trường hợp bị supersede/xóa xen giữa
                if self._is_stale_or_deleted(pid, ver):
                    self.store.mark_superseded(job["id"])
                    return True, {}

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
                    if _is_permanent_4xx(r_feed.status_code):
                        err = PermanentClientError(r_feed.status_code, _error_detail(r_feed))
                        self.store.mark_permanent_failed(job["id"], f"feed POST HTTP {r_feed.status_code}")
                        return False, {"permanent_error": err}
                    if r_feed.status_code >= 400:
                        raise GatewayError(f"feed POST HTTP {r_feed.status_code}")
                    if not r_feed.json().get("created", True):
                        r_patch = self._feed.request(
                            "PATCH", f"/posts/{pid}/moderation",
                            json={"moderation_action": action},
                            headers=self._feed_headers,
                        )
                        if r_patch.status_code == 404:
                            self.store.mark_done(job["id"], pid, ver, None)
                            return True, {"action": action, "case_id": case_id}
                        if _is_permanent_4xx(r_patch.status_code):
                            err = PermanentClientError(r_patch.status_code, _error_detail(r_patch))
                            self.store.mark_permanent_failed(job["id"], f"feed PATCH HTTP {r_patch.status_code}")
                            return False, {"permanent_error": err}
                        if r_patch.status_code >= 400:
                            raise GatewayError(f"feed PATCH HTTP {r_patch.status_code}")
                else:
                    r_patch = self._feed.request(
                        "PATCH", f"/posts/{pid}/moderation",
                        json={"moderation_action": action},
                        headers=self._feed_headers,
                    )
                    if r_patch.status_code == 404:
                        # Chỉ tạo bài nếu chưa từng bị đánh dấu xóa trong gateway
                        if self._is_stale_or_deleted(pid, ver):
                            self.store.mark_superseded(job["id"])
                            return True, {}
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
                        if _is_permanent_4xx(r_create.status_code):
                            err = PermanentClientError(r_create.status_code, _error_detail(r_create))
                            self.store.mark_permanent_failed(job["id"], f"feed POST HTTP {r_create.status_code}")
                            return False, {"permanent_error": err}
                        if r_create.status_code >= 400:
                            raise GatewayError(f"feed POST HTTP {r_create.status_code}")
                    elif _is_permanent_4xx(r_patch.status_code):
                        err = PermanentClientError(r_patch.status_code, _error_detail(r_patch))
                        self.store.mark_permanent_failed(job["id"], f"feed PATCH HTTP {r_patch.status_code}")
                        return False, {"permanent_error": err}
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
                if r_patch.status_code == 404:
                    # Bài đã bị xóa bên feed -> bỏ qua gọn, không thử lại mãi
                    self.store.mark_done(job["id"], pid, ver, None)
                    return True, {"action": action}
                if _is_permanent_4xx(r_patch.status_code):
                    self.store.mark_permanent_failed(job["id"], f"feed PATCH HTTP {r_patch.status_code}")
                    return False, {}
                if r_patch.status_code >= 400:
                    raise GatewayError(f"feed PATCH HTTP {r_patch.status_code}")
                self.store.mark_done(job["id"], pid, ver, action)
                return True, {"action": action}

            raise GatewayError(f"kind không hỗ trợ: {kind}")
        except (httpx.HTTPError, OSError, GatewayError) as e:
            err_text = f"{type(e).__name__}: {e}"
            if "HTTP 401" in err_text or "HTTP 403" in err_text:
                log.warning("Lỗi xác thực/cấu hình token khi chạy job %s #%d (%s); giữ lại để thử lại",
                            kind, job["id"], err_text)
            max_delay = RESTRICTIVE_MAX_BACKOFF_S if _is_restrictive_job(kind, payload) else 60.0
            self.store.mark_retryable_failed(job["id"], err_text, int(job["attempts"]), max_delay_s=max_delay)
            return False, {"case_id": payload.get("case_id")}

    def sync_moderation_changes(self) -> dict:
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

    def flush_outbox(self, ignore_backoff: bool = False) -> dict:
        done = 0
        failed = 0
        with self._lock:
            for job in self.store.list_pending(limit=200, ignore_backoff=ignore_backoff):
                ok, _ = self._execute_job(job)
                if ok:
                    done += 1
                else:
                    failed += 1
        return {"done": done, "failed": failed}

    def flush(self, ignore_backoff: bool = True) -> dict:
        out = self.flush_outbox(ignore_backoff=ignore_backoff)
        changes = self.sync_moderation_changes()
        return {"outbox": out, "changes": changes, "pending": self.store.pending_count()}

    def run_forever(self, stop: threading.Event, interval_s: float = 2.0) -> None:
        while not stop.wait(interval_s):
            try:
                self.flush(ignore_backoff=False)
            except Exception as e:
                log.warning("Gateway worker lỗi: %s", type(e).__name__)
