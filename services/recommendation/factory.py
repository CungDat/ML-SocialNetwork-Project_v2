"""Dựng RecommendationService từ dữ liệu mô phỏng và mô hình do scripts/eval_newsfeed.py lưu."""
from __future__ import annotations

import json
import logging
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


def build_service(data_dir: Path | None = None, newsfeed_cfg: dict | None = None) -> RecommendationService:
    newsfeed_cfg = newsfeed_cfg or load_config("newsfeed")
    data_dir = Path(data_dir) if data_dir else ROOT / newsfeed_cfg["output_dir"]
    data, manifest = load_observable(data_dir)
    return RecommendationService(data, newsfeed_cfg, load_config("recommendation"),
                                 load_model(data_dir, manifest["sha256"]))
