"""Registry mô hình cho chế độ live newsfeed (G4). Không tự kích hoạt mô hình mới."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

from src.newsfeed.features import FEATURES

log = logging.getLogger(__name__)


class LiveRegistryError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def active_file(registry_dir: Path) -> Path:
    return Path(registry_dir) / "active.json"


def candidate_dir(registry_dir: Path, bundle_id: str) -> Path:
    if not bundle_id or "/" in bundle_id or "\\" in bundle_id or ".." in bundle_id:
        raise LiveRegistryError(f"bundle_id không hợp lệ: {bundle_id!r}")
    return Path(registry_dir) / "candidates" / bundle_id


def active_id(registry_dir: Path) -> str | None:
    p = active_file(registry_dir)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("active")


def save_candidate(registry_dir: Path, bundle_id: str, model_str: str,
                   metrics: dict, meta: dict) -> Path:
    folder = candidate_dir(registry_dir, bundle_id)
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "ranker.txt"
    model_path.write_bytes(model_str.encode("utf-8"))
    metrics_path = folder / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "bundle_id": bundle_id,
        "created_at": time.time(),
        "features": list(FEATURES),
        "model_sha256": _sha256(model_path),
        "metrics_sha256": _sha256(metrics_path),
        "meta": meta,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


def verify_candidate(registry_dir: Path, bundle_id: str) -> dict:
    folder = candidate_dir(registry_dir, bundle_id)
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise LiveRegistryError(f"không tìm thấy ứng viên {bundle_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("features") != list(FEATURES):
        raise LiveRegistryError("danh sách feature của ứng viên không khớp hiện tại")
    model_path = folder / "ranker.txt"
    metrics_path = folder / "metrics.json"
    if not model_path.exists() or _sha256(model_path) != manifest.get("model_sha256"):
        raise LiveRegistryError("file mô hình ứng viên bị thiếu hoặc sai sha256")
    if not metrics_path.exists() or _sha256(metrics_path) != manifest.get("metrics_sha256"):
        raise LiveRegistryError("file metrics ứng viên bị thiếu hoặc sai sha256")
    return manifest


def activate(registry_dir: Path, bundle_id: str) -> dict:
    verify_candidate(registry_dir, bundle_id)
    p = active_file(registry_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = active_id(registry_dir)
    state = {"active": bundle_id, "previous": prev, "updated_at": time.time()}
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def rollback(registry_dir: Path) -> str | None:
    p = active_file(registry_dir)
    if not p.exists():
        raise LiveRegistryError("chưa có lịch sử promote để quay lại")
    state = json.loads(p.read_text(encoding="utf-8"))
    prev = state.get("previous")
    if prev is not None:
        verify_candidate(registry_dir, prev)
    new_state = {"active": prev, "previous": state.get("active"), "updated_at": time.time()}
    p.write_text(json.dumps(new_state, ensure_ascii=False, indent=2), encoding="utf-8")
    return prev


def load_active_model(registry_dir: Path):
    """Trả (_Model | None, bundle_id | None, error | None). Không làm sập khởi động khi gói hỏng/thiếu."""
    bid: str | None = None
    try:
        bid = active_id(registry_dir)
        if not bid:
            return None, None, None
        import lightgbm as lgb
        from services.recommendation.factory import _Model

        verify_candidate(registry_dir, bid)
        folder = candidate_dir(registry_dir, bid)
        booster = lgb.Booster(model_str=(folder / "ranker.txt").read_text(encoding="utf-8"))
        return _Model(booster), bid, None
    except Exception as e:
        log.exception("Không nạp được mô hình live đã promote; chuyển về heuristic")
        return None, bid, type(e).__name__  # chi tiết chỉ ở log: /health không cần token
