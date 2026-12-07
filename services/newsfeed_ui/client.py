"""Client gọi Recommendation Service (và tùy chọn Moderation Service). Không import Streamlit."""
from __future__ import annotations

import hashlib

import httpx

DEFAULT_REC_URL = "http://127.0.0.1:8100"
DEFAULT_MOD_URL = "http://127.0.0.1:8000"


class UiError(RuntimeError):
    pass


class NewsfeedClient:
    def __init__(self, rec_http, mod_http=None):
        """rec_http, mod_http: httpx.Client có base_url hoặc FastAPI TestClient."""
        self._rec = rec_http
        self._mod = mod_http

    def _call(self, http, service_name: str, method: str, url: str, **kwargs):
        if http is None:
            raise UiError(f"{service_name} chưa được cấu hình")
        try:
            response = http.request(method, url, **kwargs)
        except (httpx.HTTPError, OSError, UnicodeEncodeError) as e:
            raise UiError(f"không kết nối được tới {service_name} ({type(e).__name__})") from e
        if response.status_code == 404:
            raise UiError(f"{service_name}: không tìm thấy (404)")
        if response.status_code == 422:
            detail = response.json().get("detail")
            if isinstance(detail, list):
                detail = "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
            raise UiError(f"dữ liệu không hợp lệ: {detail}")
        if response.status_code >= 400:
            raise UiError(f"{service_name} trả mã {response.status_code}")
        return response

    def health(self) -> dict:
        return self._call(self._rec, "recommendation service", "GET", "/health").json()

    def rank(self, user_id: int, limit: int = 10, explain: bool = True,
             max_per_author: int | None = None, max_per_topic: int | None = None,
             ranker: str = "model", candidates: list[dict] | None = None) -> dict:
        payload: dict = {
            "user_id": int(user_id),
            "limit": int(limit),
            "explain": bool(explain),
            "ranker": ranker,
        }
        if max_per_author is not None:
            payload["max_per_author"] = int(max_per_author)
        if max_per_topic is not None:
            payload["max_per_topic"] = int(max_per_topic)
        if candidates is not None:
            payload["candidates"] = candidates
        return self._call(self._rec, "recommendation service", "POST", "/rank", json=payload).json()

    def moderate_text(self, text: str, content_id: str = "demo-post") -> dict:
        # Service coi (content_id, version) là bất biến: mỗi câu khác nhau phải là một nội dung khác.
        digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
        payload = {"content_id": f"{content_id}-{digest}", "text": text}
        return self._call(self._mod, "moderation service", "POST", "/moderate", json=payload).json()


def make_client(rec_url: str = DEFAULT_REC_URL, mod_url: str = DEFAULT_MOD_URL) -> NewsfeedClient:
    rec_http = httpx.Client(base_url=rec_url, timeout=10)
    mod_http = httpx.Client(base_url=mod_url, timeout=10) if mod_url else None
    return NewsfeedClient(rec_http, mod_http)
