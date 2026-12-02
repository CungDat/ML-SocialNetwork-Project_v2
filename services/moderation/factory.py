"""Dựng ModerationService từ configs/. Mô hình không nạp được thì service vẫn chạy ở chế độ rule-only."""
from __future__ import annotations

import logging
from pathlib import Path

from src.common.config import ROOT, load_config
from src.moderation.decision import DecisionEngine
from src.moderation.rules import load_rules
from services.moderation.scorer import TfidfScorer
from services.moderation.service import ModerationService
from services.moderation.store import Store

log = logging.getLogger(__name__)


def load_scorer(cfg: dict, model_path: Path | None = None) -> TfidfScorer | None:
    cal = load_config("calibration")
    path = Path(model_path) if model_path else ROOT / load_config("tfidf")["output"]["model_path"]
    calibration = ROOT / "results" / f"{cal['models']['tfidf']['report_name']}.json"
    try:
        return TfidfScorer.load(path, calibration, cfg["scorer"]["model_version"],
                                load_config("data")["preprocess"], tuple(cal["temperature"]["bounds"]),
                                cal["logit_eps"])
    except Exception:  # file thiếu/hỏng/khác phiên bản: không để service chết
        log.exception("Không nạp được mô hình; service chạy rule-only")
        return None


def build_service(db_path: Path | None = None, model_path: Path | None = None) -> ModerationService:
    cfg = load_config("service")
    engine = DecisionEngine.from_config()
    store = Store(Path(db_path) if db_path else ROOT / cfg["db"]["path"],
                  busy_timeout_s=cfg["db"]["busy_timeout_s"])
    ruleset_text = (ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8")
    return ModerationService(engine, load_rules(engine.policy), ruleset_text, load_scorer(cfg, model_path),
                             store, cfg)
