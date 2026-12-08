"""HTTP (FastAPI) bọc ModerationService. Không có logic quyết định ở đây.

Chạy: python tasks.py serve   (hoặc uvicorn services.moderation.app:create_default_app --factory)
Endpoint moderator cần header "Authorization: Bearer <token>"; token đọc từ biến môi trường trong
configs/service.yaml: auth.token_env. Không đặt token thì các endpoint đó bị tắt (503).
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from src.common.config import load_config
from services.moderation.factory import build_service
from services.moderation.service import CaseNotFound, IdempotencyConflict, InvalidContent, ModerationService
from services.moderation.store import AppealNotAllowed, CaseNotOpen, DuplicateReport, StoreError
from services.moderation.worker import Worker
from services.security import BodyLimitMiddleware, RateLimiter, bearer_dependency, usable_token

log = logging.getLogger(__name__)
MAX_ID = 2**63 - 1  # giới hạn INTEGER của SQLite


class ModerateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content_id: StrictStr
    text: StrictStr
    content_version: StrictInt = 1
    is_new_account: StrictBool = False
    author_id: StrictStr | None = None


class AppealIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: StrictStr


class ReportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reporter_id: StrictStr
    reason: StrictStr


class ResolveIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: StrictStr
    moderator_id: StrictStr
    reason: StrictStr


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: StrictStr
    label: StrictStr
    reason: StrictStr
    moderator_id: StrictStr


def _safe(part: object) -> object:
    """Tên trường do client gửi có thể chứa surrogate hoặc rất dài."""
    if isinstance(part, str):
        return part.encode("utf-8", "replace").decode("utf-8")[:80]
    return part


def _parse_bool_env(name: str, raw: str | None) -> bool:
    val = (raw or "").strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    raise RuntimeError(f"Biến môi trường {name} có giá trị không hợp lệ; dùng true/false hoặc 1/0")


def create_app(service: ModerationService, moderator_token: str | None, run_worker: bool = False,
               backend_token: str | None = None, require_tokens: bool | None = None,
               rate_limit_clock: Callable[[], float] = time.monotonic) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not run_worker:
            yield
            return
        stop = threading.Event()
        thread = threading.Thread(target=Worker(service).run_forever, args=(stop,), name="moderation-worker",
                                  daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=service.cfg["scorer"]["timeout_s"] + 5)

    app = FastAPI(title="Moderation Service", lifespan=lifespan)
    app.state.service = service
    app.add_middleware(BodyLimitMiddleware, max_bytes=service.cfg["limits"]["max_body_bytes"])
    export_cfg = load_config("feedback")
    auth_cfg = service.cfg["auth"]
    min_chars = auth_cfg["min_token_chars"]
    token = usable_token(moderator_token, min_chars, "moderator", log)
    backend_secret = usable_token(backend_token, min_chars, "backend", log)
    enforce = auth_cfg["require_tokens"] if require_tokens is None else bool(require_tokens)
    if enforce:
        missing = []
        if not token:
            missing.append(auth_cfg["token_env"])
        if not backend_secret:
            missing.append(auth_cfg["backend_token_env"])
        if not missing and token == backend_secret:
            raise RuntimeError("Từ chối khởi động: token moderator và token backend trùng nhau")
        if missing:
            raise RuntimeError(
                f"Từ chối khởi động (fail-closed): thiếu hoặc ngắn hơn {min_chars} ký tự: {', '.join(missing)}"
            )
    backend = bearer_dependency(backend_secret)
    rl_cfg = service.cfg["rate_limit"]
    limiter = RateLimiter(rl_cfg["window_s"], rl_cfg["max_keys"], clock=rate_limit_clock) if rl_cfg["enabled"] else None

    def enforce_rate_limit(request: Request, actor_kind: str | None = None, actor_id: str | None = None) -> None:
        if limiter is None:
            return
        ip = request.client.host if request.client and request.client.host else "unknown"
        targets: list[tuple[str, int]] = [(f"ip:{ip}", rl_cfg["ip_max_requests"])]
        if actor_kind and actor_id and actor_id.strip():
            targets.append((f"{actor_kind}:{actor_id.strip()}", rl_cfg["actor_max_requests"]))
        retry_after = limiter.check(targets)
        if retry_after is not None:
            raise HTTPException(429, "vượt giới hạn tần suất", headers={"Retry-After": str(retry_after)})

    def moderator(authorization: str | None = Header(default=None)) -> None:
        if not token:
            raise HTTPException(503, "endpoint moderator đang tắt: chưa cấu hình token")
        scheme, _, given = (authorization or "").partition(" ")
        if scheme != "Bearer" or not hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(401, "token không hợp lệ", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Không trả lại giá trị client gửi (văn bản người dùng; có thể không mã hóa được)
        errors = [{"loc": [_safe(p) for p in e["loc"]], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    def handler(status: int, detail: str | None = None):
        def handle(_: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": detail or str(exc)}, status_code=status)
        return handle

    app.add_exception_handler(InvalidContent, handler(422))
    app.add_exception_handler(IdempotencyConflict, handler(409))
    app.add_exception_handler(CaseNotOpen, handler(409))
    app.add_exception_handler(AppealNotAllowed, handler(409))
    app.add_exception_handler(DuplicateReport, handler(409))
    app.add_exception_handler(CaseNotFound, handler(404, "không có case"))

    @app.exception_handler(StoreError)
    def store_down(_: Request, exc: StoreError) -> JSONResponse:
        log.error("Lỗi lưu trữ: %s", exc)
        return JSONResponse({"detail": "lưu trữ tạm thời không dùng được"}, status_code=503)

    @app.post("/moderate", dependencies=[Depends(backend)])
    def moderate(request: Request, body: ModerateIn) -> dict:
        enforce_rate_limit(request, "author", body.author_id)
        return service.moderate(body.content_id, body.text, body.content_version, body.is_new_account,
                                body.author_id)

    @app.post("/events", status_code=202, dependencies=[Depends(backend)])
    def events(request: Request, body: ModerateIn) -> dict:
        enforce_rate_limit(request, "author", body.author_id)
        return service.enqueue(body.content_id, body.text, body.content_version, body.is_new_account,
                               body.author_id)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return service.metrics_text()

    @app.get("/health")
    def health() -> dict:
        return {**service.health(), "backend_auth": bool(backend_secret)}

    @app.get("/queue", dependencies=[Depends(moderator)])
    def queue(limit: int | None = Query(default=None, ge=1, le=service.cfg["queue"]["max_limit"]),
              offset: int = Query(default=0, ge=0, le=MAX_ID)) -> dict:
        return service.queue(limit, offset)

    @app.post("/cases/{case_id}/appeal", status_code=201, dependencies=[Depends(backend)])
    def appeal(request: Request, body: AppealIn, case_id: int = Path(ge=1, le=MAX_ID)) -> dict:
        enforce_rate_limit(request)
        return service.appeal(case_id, body.reason)

    @app.post("/cases/{case_id}/report", status_code=201, dependencies=[Depends(backend)])
    def report_content(request: Request, body: ReportIn, case_id: int = Path(ge=1, le=MAX_ID)) -> dict:
        enforce_rate_limit(request, "reporter", body.reporter_id)
        return service.report_content(case_id, body.reason, body.reporter_id)

    @app.get("/export/sample", dependencies=[Depends(moderator)])
    def sample(n: int = Query(ge=1, le=10000), seed: int = Query(default=0, ge=0, le=MAX_ID)) -> dict:
        return service.sample_content(n, seed)

    @app.get("/export/ops", dependencies=[Depends(moderator)])
    def ops() -> dict:
        return service.ops_summary()

    @app.get("/appeals", dependencies=[Depends(moderator)])
    def appeals() -> dict:
        return {"items": service.open_appeals()}

    @app.post("/appeals/{appeal_id}/resolve", dependencies=[Depends(moderator)])
    def resolve(body: ResolveIn, appeal_id: int = Path(ge=1, le=MAX_ID)) -> dict:
        return service.resolve_appeal(appeal_id, body.outcome, body.moderator_id, body.reason)

    @app.get("/authors/{author_id}/strikes", dependencies=[Depends(moderator)])
    def strikes(author_id: str) -> dict:
        return service.author_standing(author_id)

    @app.post("/jobs/requeue", dependencies=[Depends(moderator)])
    def requeue() -> dict:
        return service.requeue_dead_jobs()

    @app.get("/export/labels", dependencies=[Depends(moderator)])
    def export_labels(after: int = Query(default=0, ge=0, le=MAX_ID),
                      limit: int = Query(default=export_cfg["page_size"], ge=1,
                                         le=export_cfg["max_page_size"])) -> dict:
        return service.export_labels(after, limit)

    @app.get("/changes", dependencies=[Depends(moderator)])
    def changes(since: float = Query(default=0.0, ge=0.0),
                limit: int = Query(default=200, ge=1, le=1000)) -> dict:
        return service.decision_changes(since, limit)

    @app.get("/cases/{case_id}", dependencies=[Depends(moderator)])
    def case(case_id: int = Path(ge=1, le=MAX_ID)) -> dict:
        return service.get_case(case_id)

    @app.post("/cases/{case_id}/review", dependencies=[Depends(moderator)])
    def review(body: ReviewIn, case_id: int = Path(ge=1, le=MAX_ID)) -> dict:
        return service.review(case_id, body.action, body.label, body.reason, body.moderator_id)

    return app


def create_default_app() -> FastAPI:
    service = build_service()
    auth = service.cfg["auth"]
    req_env = auth["require_tokens_env"]
    require = auth["require_tokens"] or _parse_bool_env(req_env, os.environ.get(req_env))
    return create_app(service, os.environ.get(auth["token_env"]), run_worker=service.cfg["worker"]["enabled"],
                      backend_token=os.environ.get(auth["backend_token_env"]), require_tokens=require)
