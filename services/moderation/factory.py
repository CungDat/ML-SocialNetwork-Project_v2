"""Dựng ModerationService từ configs/. Mô hình không nạp được thì service vẫn chạy ở chế độ rule-only."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from src.common.config import ROOT, load_config
from src.moderation import registry
from src.moderation.decision import DecisionEngine
from src.moderation.rules import load_rules
from services.moderation.scorer import TfidfScorer
from services.moderation.service import ModerationService, VALID_SCORER_KINDS
from services.moderation.store import Store

log = logging.getLogger(__name__)


def _load(model_path: Path, calibration_path: Path, version: str) -> TfidfScorer:
    cal = load_config("calibration")
    return TfidfScorer.load(model_path, calibration_path, version, load_config("data")["preprocess"],
                            tuple(cal["temperature"]["bounds"]), cal["logit_eps"])


def load_bundle_scorer(cfg: dict, path: Path) -> TfidfScorer:
    """Scorer từ một gói trong registry; kiểm checksum trước khi nạp."""
    manifest = registry.verify_bundle(path)
    return _load(Path(path) / registry.MODEL_FILE, Path(path) / registry.CALIBRATION_FILE, manifest["id"])


def _load_phobert(cfg: dict):
    from services.moderation.phobert_scorer import PhoBertScorer  # torch chỉ cần ở nhánh này

    p, train_cfg = cfg["scorer"]["phobert"], load_config("phobert")
    return PhoBertScorer.load(
        ROOT / p["model_dir"], ROOT / p["calibration"], p["model_version"], load_config("data")["preprocess"],
        tuple(load_config("calibration")["temperature"]["bounds"]), train_cfg["segmenter"],
        train_cfg["train"]["max_len"], p["expected_sha256_prefix"])


def _load_onnx(cfg: dict):
    from services.moderation.onnx_scorer import OnnxPhoBertScorer  # onnxruntime chỉ cần ở nhánh này

    o, train_cfg = cfg["scorer"]["onnx"], load_config("phobert")
    return OnnxPhoBertScorer.load(
        ROOT / o["model_path"], ROOT / o["tokenizer_dir"], ROOT / o["calibration"], o["model_version"],
        load_config("data")["preprocess"], tuple(load_config("calibration")["temperature"]["bounds"]),
        train_cfg["segmenter"], train_cfg["train"]["max_len"], o["expected_sha256_prefix"])


def load_scorer(cfg: dict, model_path: Path | None = None, registry_dir: Path | None = None) -> TfidfScorer | None:
    """model_path chỉ định thẳng; nếu không thì theo con trỏ registry; không có con trỏ thì mô hình mặc định.
    Con trỏ hoặc gói hỏng -> None (rule-only), KHÔNG lặng lẽ quay về mô hình mặc định."""
    reg = Path(registry_dir) if registry_dir else ROOT / load_config("feedback")["registry_dir"]
    try:
        if model_path is None and cfg["scorer"]["kind"] == "phobert":
            return _load_phobert(cfg)
        if model_path is None and cfg["scorer"]["kind"] == "onnx":
            return _load_onnx(cfg)
        if model_path is None:
            active = registry.active_id(reg)
            if active:
                return load_bundle_scorer(cfg, registry.bundle_path(reg, active))
        cal = load_config("calibration")
        path = Path(model_path) if model_path else ROOT / load_config("tfidf")["output"]["model_path"]
        calibration = ROOT / "results" / f"{cal['models']['tfidf']['report_name']}.json"
        return _load(path, calibration, cfg["scorer"]["model_version"])
    except Exception:  # file thiếu/hỏng/khác phiên bản: không để service chết
        log.exception("Không nạp được mô hình; service chạy rule-only")
        return None


def service_config() -> dict:
    """Cấu hình service; MODERATION_SCORER_KIND (nếu đặt) ghi đè scorer.kind, giá trị lạ bị chặn khi khởi động."""
    cfg = load_config("service")
    kind = os.environ.get("MODERATION_SCORER_KIND", "").strip()
    if kind:
        if kind not in VALID_SCORER_KINDS:
            raise ValueError(f"MODERATION_SCORER_KIND / scorer.kind phải thuộc {VALID_SCORER_KINDS}, nhận {kind!r}")
        return {**cfg, "scorer": {**cfg["scorer"], "kind": kind}}
    return cfg


def build_service(db_path: Path | None = None, model_path: Path | None = None,
                  registry_dir: Path | None = None) -> ModerationService:
    cfg = service_config()
    engine = DecisionEngine.from_config()
    env_db = os.environ.get("MODERATION_DB_PATH", "").strip()
    resolved_db = Path(db_path) if db_path else (Path(env_db) if env_db else ROOT / cfg["db"]["path"])
    store = Store(resolved_db, busy_timeout_s=cfg["db"]["busy_timeout_s"])
    ruleset_text = (ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8")
    return ModerationService(engine, load_rules(engine.policy), ruleset_text,
                             load_scorer(cfg, model_path, registry_dir),
                             store, cfg)
