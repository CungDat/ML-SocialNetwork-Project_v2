"""Dựng RecommendationService từ dữ liệu mô phỏng và mô hình do scripts/eval_newsfeed.py lưu."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from src.common.config import ROOT, load_config
from src.newsfeed.features import FEATURES, load_observable
from services.recommendation.service import RecommendationService

log = logging.getLogger(__name__)


class _Model:
    def __init__(self, booster):
        self._booster = booster

    def predict(self, table):
        return self._booster.predict(table[list(FEATURES)])

    def predict_contrib(self, table):
        return self._booster.predict(table[list(FEATURES)], pred_contrib=True)


def load_model(data_dir: Path, source_sha256: dict) -> _Model | None:
    """None nếu thiếu, hỏng, hoặc mô hình được train trên dữ liệu/feature khác."""
    try:
        import lightgbm as lgb

        folder = Path(data_dir) / "models"
        meta = json.loads((folder / "ranker.json").read_text(encoding="utf-8"))
        if meta["source_sha256"] != source_sha256 or not set(FEATURES) == set(meta["features"]):
            raise ValueError("mô hình không khớp dữ liệu hiện tại; chạy lại scripts/eval_newsfeed.py")
        return _Model(lgb.Booster(model_str=(folder / "ranker.txt").read_text(encoding="utf-8")))
    except Exception:
        log.exception("Không nạp được mô hình xếp hạng; service xếp theo mới nhất")
        return None


def resolve_mode(cfg: dict) -> str:
    raw = os.environ.get("RECOMMENDATION_MODE")
    mode = (raw if raw is not None else cfg.get("mode", "sim")).strip().lower()
    if mode not in ("sim", "live"):
        raise ValueError(f"mode không hợp lệ: {mode!r} (chỉ chấp nhận 'sim' hoặc 'live')")
    return mode


def build_service(data_dir: Path | None = None, newsfeed_cfg: dict | None = None) -> RecommendationService:
    newsfeed_cfg = newsfeed_cfg or load_config("newsfeed")
    data_dir = Path(data_dir) if data_dir else ROOT / newsfeed_cfg["output_dir"]
    data, manifest = load_observable(data_dir)
    return RecommendationService(data, newsfeed_cfg, load_config("recommendation"),
                                 load_model(data_dir, manifest["sha256"]))


def build_live_service(rec_cfg: dict | None = None, newsfeed_cfg: dict | None = None):
    from services.recommendation.live_service import LiveRecommendationService
    from services.recommendation.live_store import LiveFeedStore
    from src.newsfeed.live_registry import load_active_model

    rec_cfg = rec_cfg or load_config("recommendation")
    newsfeed_cfg = newsfeed_cfg or load_config("newsfeed")
    env_db = os.environ.get("RECOMMENDATION_LIVE_DB_PATH", "").strip()
    env_reg = os.environ.get("RECOMMENDATION_LIVE_REGISTRY_DIR", "").strip()
    db_path = Path(env_db) if env_db else Path(rec_cfg["live"]["db_path"])
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    reg_dir = Path(env_reg) if env_reg else Path(rec_cfg["live"]["registry_dir"])
    if not reg_dir.is_absolute():
        reg_dir = ROOT / reg_dir
    store = LiveFeedStore(db_path)
    model, model_id, model_error = load_active_model(reg_dir)
    return LiveRecommendationService(
        store, newsfeed_cfg, rec_cfg, model=model, model_id=model_id, model_error=model_error
    )
