"""HTTP API cho Gateway ghép Moderation -> Live Recommendation Service (H1 + Review 5)."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from services.gateway.outbox import GatewayStore, GatewayStoreError, PostDeletedError, StaleVersionError
from services.gateway.service import GatewayService, PermanentClientError
from services.security import BodyLimitMiddleware, bearer_dependency, usable_token
from src.common.config import ROOT, load_config

log = logging.getLogger(__name__)


class GatewayPostIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    post_id: StrictStr
    author_id: StrictStr
    text: StrictStr
    created_at: StrictInt
    topic: StrictStr | None = None
    content_version: StrictInt = 1
    is_new_account: StrictBool = False


def create_gateway_app(service: GatewayService, api_token: str,
                       run_worker: bool = False, poll_interval_s: float = 2.0) -> FastAPI:
    valid_token = usable_token(api_token, 16, "GATEWAY_API_TOKEN", log)
    if not valid_token:
        raise ValueError("Gateway bắt buộc GATEWAY_API_TOKEN (>= 16 ký tự)")
    require_api = bearer_dependency(valid_token)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not run_worker:
            yield
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=service.run_forever, args=(stop, poll_interval_s), name="gateway-sync", daemon=True
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5)

    app = FastAPI(title="Moderation-Feed Gateway", lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, max_bytes=load_config("recommendation")["limits"]["max_body_bytes"])

    @app.exception_handler(StaleVersionError)
    def stale_ver(_: Request, exc: StaleVersionError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(PostDeletedError)
    def post_deleted(_: Request, exc: PostDeletedError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(PermanentClientError)
    def perm_err(_: Request, exc: PermanentClientError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(GatewayStoreError)
    def store_err(_: Request, exc: GatewayStoreError) -> JSONResponse:
        log.error("Gateway store lỗi: %s", type(exc).__name__)
        return JSONResponse({"detail": "lỗi lưu trữ tạm thời"}, status_code=503)

    @app.get("/health")
    def health() -> dict:
        return service.health()

    @app.post("/posts", dependencies=[Depends(require_api)])
    def submit_post(body: GatewayPostIn):
        if body.content_version < 1:
            return JSONResponse({"detail": "content_version phải >= 1"}, status_code=422)
        res = service.submit_post(
            body.post_id, body.author_id, body.text, body.created_at,
            topic=body.topic, content_version=body.content_version, is_new_account=body.is_new_account,
        )
        status_code = 200 if res["status"] == "synced" else 202
        return JSONResponse(res, status_code=status_code)

    @app.delete("/posts/{post_id}", dependencies=[Depends(require_api)])
    def delete_post(post_id: str) -> dict:
        return service.delete_post(post_id)

    @app.delete("/authors/{author_id}", dependencies=[Depends(require_api)])
    def delete_author(author_id: str) -> dict:
        return service.delete_author(author_id)

    @app.post("/sync", dependencies=[Depends(require_api)])
    def sync_now() -> dict:
        return service.flush(ignore_backoff=True)

    return app


def create_default_app() -> FastAPI:
    db_path = Path(os.environ.get("GATEWAY_DB_PATH", str(ROOT / "var" / "gateway.sqlite")))
    mod_url = os.environ.get("MODERATION_URL", "http://127.0.0.1:8000")
    feed_url = os.environ.get("RECOMMENDATION_URL", "http://127.0.0.1:8100")
    mod_bk = os.environ.get("BACKEND_TOKEN", "")
    mod_adm = os.environ.get("MODERATOR_TOKEN", "")
    feed_api = os.environ.get("RECOMMENDATION_API_TOKEN", "")
    feed_adm = os.environ.get("RECOMMENDATION_ADMIN_TOKEN", "")
    gw_token = os.environ.get("GATEWAY_API_TOKEN", feed_api)

    store = GatewayStore(db_path)
    svc = GatewayService(
        store,
        mod_http=httpx.Client(base_url=mod_url, timeout=10.0, trust_env=False),
        feed_http=httpx.Client(base_url=feed_url, timeout=10.0, trust_env=False),
        mod_backend_token=mod_bk,
        mod_moderator_token=mod_adm,
        feed_api_token=feed_api,
        feed_admin_token=feed_adm,
    )
    return create_gateway_app(svc, api_token=gw_token, run_worker=True)
