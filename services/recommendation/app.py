"""HTTP cho Recommendation Service. Chạy: python tasks.py serve-rec. Chỉ mở ở máy cục bộ, không xác thực."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from src.common.config import load_config
from services.recommendation.factory import build_service
from services.recommendation.service import InvalidRequest, RecommendationService, UnknownUser
from services.security import BodyLimitMiddleware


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


def create_default_app() -> FastAPI:
    return create_app(build_service())
