"""HTTP cho Recommendation Service. Chạy: python tasks.py serve-rec. Chỉ mở ở máy cục bộ, không xác thực."""
from __future__ import annotations

import logging
import os

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from src.common.config import load_config
from services.recommendation.factory import build_live_service, build_service, resolve_mode
from services.recommendation.live_store import NotFoundError, StoreError
from services.recommendation.service import InvalidRequest, RecommendationService, UnknownUser
from services.security import BodyLimitMiddleware, RateLimiter, bearer_dependency, usable_token

log = logging.getLogger(__name__)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    post_id: StrictInt
    moderation_action: StrictStr | None = None


class RankIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: StrictInt
    now: StrictInt | None = None
    limit: StrictInt | None = None
    candidates: list[Candidate] | None = None
    explain: StrictBool = False
    max_per_author: StrictInt | None = None
    max_per_topic: StrictInt | None = None
    ranker: StrictStr = "model"


def create_app(service: RecommendationService) -> FastAPI:
    app = FastAPI(title="Recommendation Service (dữ liệu MÔ PHỎNG)")
    app.add_middleware(BodyLimitMiddleware, max_bytes=load_config("recommendation")["limits"]["max_body_bytes"])

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p).encode("utf-8", "replace").decode("utf-8")[:80] for p in e["loc"]],
                   "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(InvalidRequest)
    def bad(_: Request, exc: InvalidRequest) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(UnknownUser)
    def missing(_: Request, exc: UnknownUser) -> JSONResponse:
        return JSONResponse({"detail": "không có người dùng này"}, status_code=404)

    @app.post("/rank")
    def rank(body: RankIn) -> dict:
        candidates = None if body.candidates is None else [c.model_dump() for c in body.candidates]
        return service.rank(
            body.user_id, body.now, candidates, body.limit,
            explain=body.explain,
            max_per_author=body.max_per_author,
            max_per_topic=body.max_per_topic,
            ranker=body.ranker,
        )

    @app.get("/health")
    def health() -> dict:
        return service.health()

    return app


class UserUpsertIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    created_at: StrictInt | None = None


class FriendshipIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_a: StrictStr
    user_b: StrictStr
    created_at: StrictInt | None = None


class PostCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    post_id: StrictStr
    author_id: StrictStr
    topic: StrictStr | None = None
    created_at: StrictInt
    moderation_action: StrictStr | None = None


class PostModerationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moderation_action: StrictStr | None = None


class ImpressionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: StrictStr
    user_id: StrictStr
    post_id: StrictStr
    shown_at: StrictInt
    request_id: StrictStr | None = None
    position: StrictInt | None = None


class ImpressionBatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ImpressionIn]


class EventIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: StrictStr
    user_id: StrictStr
    post_id: StrictStr
    type: StrictStr
    at: StrictInt
    request_id: StrictStr | None = None


class LiveRankIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: StrictStr
    now: StrictInt | None = None
    limit: StrictInt | None = None
    explain: StrictBool = False
    max_per_author: StrictInt | None = None
    max_per_topic: StrictInt | None = None
    ranker: StrictStr | None = None
    cursor: StrictStr | None = None


def create_live_app(service, api_token: str, admin_token: str,
                    rate_limiter: RateLimiter | None = None) -> FastAPI:
    rec_cfg = service.cfg
    live_cfg = rec_cfg["live"]
    min_chars = int(live_cfg["auth"]["min_token_chars"])
    valid_api = usable_token(api_token, min_chars, "RECOMMENDATION_API_TOKEN", log)
    valid_admin = usable_token(admin_token, min_chars, "RECOMMENDATION_ADMIN_TOKEN", log)
    if not valid_api or not valid_admin:
        raise ValueError(
            f"chế độ live bắt buộc RECOMMENDATION_API_TOKEN và RECOMMENDATION_ADMIN_TOKEN (>= {min_chars} ký tự)"
        )

    rl_cfg = live_cfg["rate_limit"]
    limiter = rate_limiter
    if limiter is None and rl_cfg.get("enabled", True):
        limiter = RateLimiter(rl_cfg["window_s"], rl_cfg["max_keys"])

    require_api = bearer_dependency(valid_api)
    require_admin = bearer_dependency(valid_admin)

    app = FastAPI(title="Recommendation Service (LIVE)")
    app.add_middleware(BodyLimitMiddleware, max_bytes=rec_cfg["limits"]["max_body_bytes"])

    def _check_rate(request: Request, user_id: str | None = None) -> JSONResponse | None:
        if limiter is None:
            return None
        ip = request.client.host if request.client else "unknown"
        targets = [(f"ip:{ip}", int(rl_cfg["max_requests_per_ip"]))]
        if user_id:
            targets.append((f"user:{user_id}", int(rl_cfg["max_requests_per_user"])))
        wait = limiter.check(targets)
        if wait is not None:
            return JSONResponse({"detail": "quá giới hạn tần suất"}, status_code=429,
                                headers={"Retry-After": str(wait)})
        return None

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p).encode("utf-8", "replace").decode("utf-8")[:80] for p in e["loc"]],
                   "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(InvalidRequest)
    def bad(_: Request, exc: InvalidRequest) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(UnknownUser)
    def missing_user(_: Request, exc: UnknownUser) -> JSONResponse:
        return JSONResponse({"detail": "không tìm thấy người dùng"}, status_code=404)

    @app.exception_handler(NotFoundError)
    def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "không tìm thấy tài nguyên"}, status_code=404)

    @app.exception_handler(StoreError)
    def store_err(_: Request, exc: StoreError) -> JSONResponse:
        log.error("Lỗi lưu trữ live: %s", type(exc).__name__)
        return JSONResponse({"detail": "lỗi lưu trữ tạm thời"}, status_code=503)

    @app.exception_handler(Exception)
    def unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("Lỗi không mong đợi: %s", type(exc).__name__)
        return JSONResponse({"detail": "lỗi hệ thống"}, status_code=500)

    @app.get("/health")
    def health() -> dict:
        return service.health()

    @app.put("/users/{user_id}", dependencies=[Depends(require_api)])
    def upsert_user(user_id: str, request: Request, body: UserUpsertIn | None = None):
        limited = _check_rate(request, user_id)
        if limited is not None:
            return limited
        return service.upsert_user(user_id, None if body is None else body.created_at)

    @app.delete("/users/{user_id}", dependencies=[Depends(require_admin)])
    def delete_user(user_id: str, request: Request):
        limited = _check_rate(request)
        if limited is not None:
            return limited
        return service.delete_user(user_id)

    @app.put("/friendships", dependencies=[Depends(require_api)])
    def add_friendship(body: FriendshipIn, request: Request):
        limited = _check_rate(request, body.user_a)
        if limited is not None:
            return limited
        return service.add_friendship(body.user_a, body.user_b, body.created_at)

    @app.delete("/friendships", dependencies=[Depends(require_api)])
    def remove_friendship(body: FriendshipIn, request: Request):
        limited = _check_rate(request, body.user_a)
        if limited is not None:
            return limited
        return service.remove_friendship(body.user_a, body.user_b)

    @app.post("/posts", dependencies=[Depends(require_api)])
    def create_post(body: PostCreateIn, request: Request):
        limited = _check_rate(request, body.author_id)
        if limited is not None:
            return limited
        return service.create_post(body.post_id, body.author_id, body.created_at, body.topic, body.moderation_action)

    @app.patch("/posts/{post_id}/moderation", dependencies=[Depends(require_api)])
    def update_post_moderation(post_id: str, body: PostModerationIn, request: Request):
        limited = _check_rate(request)
        if limited is not None:
            return limited
        return service.update_post_moderation(post_id, body.moderation_action)

    @app.delete("/posts/{post_id}", dependencies=[Depends(require_api)])
    def delete_post(post_id: str, request: Request):
        limited = _check_rate(request)
        if limited is not None:
            return limited
        return service.delete_post(post_id)

    @app.post("/impressions", dependencies=[Depends(require_api)])
    def record_impression(body: ImpressionIn, request: Request):
        limited = _check_rate(request, body.user_id)
        if limited is not None:
            return limited
        return service.record_impression(
            body.event_id, body.user_id, body.post_id, body.shown_at,
            request_id=body.request_id, position=body.position,
        )

    @app.post("/impressions/batch", dependencies=[Depends(require_api)])
    def record_impressions_batch(body: ImpressionBatchIn, request: Request):
        user_id = body.items[0].user_id if body.items else None
        limited = _check_rate(request, user_id)
        if limited is not None:
            return limited
        return service.record_impressions_batch([item.model_dump() for item in body.items])

    @app.post("/events", dependencies=[Depends(require_api)])
    def record_event(body: EventIn, request: Request):
        limited = _check_rate(request, body.user_id)
        if limited is not None:
            return limited
        return service.record_event(
            body.event_id, body.user_id, body.post_id, body.type, body.at,
            request_id=body.request_id,
        )

    @app.post("/rank", dependencies=[Depends(require_api)])
    def rank_live(body: LiveRankIn, request: Request):
        limited = _check_rate(request, body.user_id)
        if limited is not None:
            return limited
        return service.rank(
            body.user_id, now=body.now, limit=body.limit, explain=body.explain,
            max_per_author=body.max_per_author, max_per_topic=body.max_per_topic,
            ranker=body.ranker, cursor=body.cursor,
        )

    @app.get("/stats", dependencies=[Depends(require_admin)])
    def stats(request: Request):
        limited = _check_rate(request)
        if limited is not None:
            return limited
        return service.stats()

    return app


def create_default_app() -> FastAPI:
    rec_cfg = load_config("recommendation")
    mode = resolve_mode(rec_cfg)
    if mode == "live":
        return create_live_app(
            build_live_service(rec_cfg=rec_cfg),
            api_token=os.environ.get("RECOMMENDATION_API_TOKEN", ""),
            admin_token=os.environ.get("RECOMMENDATION_ADMIN_TOKEN", ""),
        )
    return create_app(build_service())
