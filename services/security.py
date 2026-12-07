"""Phần bảo vệ dùng chung cho các service HTTP: giới hạn kích thước body, token Bearer và giới hạn tần suất."""
from __future__ import annotations

import hmac
import json
import math
import threading
import time
from collections import OrderedDict, deque
from typing import Callable

from fastapi import Header, HTTPException


class BodyLimitMiddleware:
    """ASGI thuần: từ chối (413) body vượt giới hạn trước khi parse; đếm cả khi không có Content-Length."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            await self._refuse(send)
            return
        seen, tripped = 0, False

        async def counting_receive():
            nonlocal seen, tripped
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    tripped = True
                    raise _TooLarge
            return message

        async def guarded_send(message):
            if not tripped:  # FastAPI đổi lỗi đọc body thành 400: bỏ phản hồi đó, trả 413 ở dưới
                await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _TooLarge:
            pass
        if tripped:
            await self._refuse(send)

    async def _refuse(self, send) -> None:
        body = json.dumps({"detail": f"body vượt quá {self.max_bytes} byte"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _TooLarge(Exception):
    pass


def bearer_dependency(token: str):
    """Dependency kiểm tra Bearer; token rỗng nghĩa là không bắt xác thực."""
    secret = token.encode("utf-8")

    def check(authorization: str | None = Header(default=None)) -> None:
        if not secret:
            return
        scheme, _, given = (authorization or "").partition(" ")
        if scheme != "Bearer" or not hmac.compare_digest(given.encode("utf-8"), secret):
            raise HTTPException(401, "token không hợp lệ", headers={"WWW-Authenticate": "Bearer"})

    return check


def usable_token(raw: str | None, min_chars: int, what: str, log) -> str:
    token = (raw or "").strip()
    if token and len(token) < min_chars:
        log.warning("Token %s ngắn hơn %d ký tự: bị bỏ qua", what, min_chars)
        return ""
    return token


class RateLimiter:
    """Giới hạn tần suất cửa sổ trượt trong bộ nhớ, có trần số khóa (LRU).

    Giới hạn: chỉ có tác dụng trong một tiến trình; sau reverse proxy thì IP là của proxy.
    """

    def __init__(self, window_s: float, max_keys: int, clock: Callable[[], float] = time.monotonic):
        if window_s <= 0 or max_keys < 1:
            raise ValueError("window_s phải > 0 và max_keys phải >= 1")
        self.window_s = float(window_s)
        self.max_keys = int(max_keys)
        self.clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, targets: list[tuple[str, int]]) -> int | None:
        """Kiểm tra mọi cặp (khóa, giới hạn) nguyên tử. Trả None nếu cho qua, hoặc số giây Retry-After (>= 1)."""
        if not targets:
            return None
        with self._lock:
            now = float(self.clock())
            cutoff = now - self.window_s
            retry_after = 0
            for key, limit in targets:
                bucket = self._buckets.get(key)
                if bucket is not None:
                    while bucket and bucket[0] <= cutoff:
                        bucket.popleft()
                    if not bucket:
                        del self._buckets[key]
                        bucket = None
                if bucket is not None and len(bucket) >= limit:
                    wait = max(1, math.ceil(bucket[0] + self.window_s - now))
                    if wait > retry_after:
                        retry_after = wait
            if retry_after:
                return retry_after
            for key, _ in targets:
                bucket = self._buckets.get(key)
                if bucket is None:
                    while len(self._buckets) >= self.max_keys:
                        self._buckets.popitem(last=False)
                    bucket = deque()
                    self._buckets[key] = bucket
                else:
                    self._buckets.move_to_end(key)
                bucket.append(now)
            return None
