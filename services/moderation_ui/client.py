"""Gọi API moderator. Không có Streamlit ở đây nên test được không cần trình duyệt."""
from __future__ import annotations

import httpx

MESSAGES = {401: "token không hợp lệ", 404: "không có case này", 409: "case đã được người khác duyệt hoặc đã đóng",
            503: "service chưa sẵn sàng (hoặc endpoint moderator đang tắt)"}


class UiError(RuntimeError):
    pass


class ModeratorClient:
    def __init__(self, http, token: str):
        """http: httpx.Client có base_url, hoặc TestClient."""
        self._http, self._token = http, token

    def _call(self, method: str, url: str, **kwargs):
        headers = {"Authorization": f"Bearer {self._token}"}
        try:
            response = self._http.request(method, url, headers=headers, **kwargs)
        except (httpx.HTTPError, UnicodeEncodeError) as e:
            raise UiError(f"không kết nối được tới service ({type(e).__name__})") from e
        if response.status_code == 422:
            detail = response.json().get("detail")
            if isinstance(detail, list):
                detail = "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
            raise UiError(f"dữ liệu không hợp lệ: {detail}")
        if response.status_code >= 400:
            raise UiError(MESSAGES.get(response.status_code, f"service trả mã {response.status_code}"))
        return response

    def health(self) -> dict:
        return self._call("GET", "/health").json()

    def queue(self, limit: int, offset: int) -> dict:
        return self._call("GET", "/queue", params={"limit": limit, "offset": offset}).json()

    def case(self, case_id: int) -> dict:
        return self._call("GET", f"/cases/{int(case_id)}").json()

    def review(self, case_id: int, action: str, label: str, reason: str, moderator_id: str) -> dict:
        body = {"action": action, "label": label, "reason": reason, "moderator_id": moderator_id}
        return self._call("POST", f"/cases/{int(case_id)}/review", json=body).json()

    def requeue(self) -> int:
        return self._call("POST", "/jobs/requeue").json()["requeued"]

    def metrics(self) -> list[tuple[str, str, float]]:
        """[(tên, nhãn, giá trị)] từ /metrics."""
        out = []
        for line in self._call("GET", "/metrics").text.splitlines():
            if line and not line.startswith("#"):
                key, value = line.rsplit(" ", 1)
                name, _, labels = key.partition("{")
                out.append((name, labels.rstrip("}"), float(value)))
        return out


def make_client(url: str, token: str) -> ModeratorClient:
    return ModeratorClient(httpx.Client(base_url=url, timeout=10), token)
