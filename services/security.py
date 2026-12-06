"""Phần bảo vệ dùng chung cho các service HTTP: giới hạn kích thước body và token Bearer."""
from __future__ import annotations

import hmac
import json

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
