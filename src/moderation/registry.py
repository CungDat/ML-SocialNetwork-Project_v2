"""Gói mô hình: thư mục <registry>/<id>/ gồm mô hình, nhiệt độ hiệu chỉnh và manifest có sha256.

Gói không bao giờ bị ghi đè. Bản đang dùng do file con trỏ <registry>/active.json chỉ định; không có con trỏ
(hoặc con trỏ ghi null) nghĩa là dùng mô hình mặc định. Chỉ scripts/promote.py (người chạy) đổi con trỏ.
joblib là pickle: chỉ nạp gói do chính dự án tạo trong registry của mình.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib

MODEL_FILE = "model.joblib"
CALIBRATION_FILE = "calibration.json"   # cùng dạng {"metrics": {"temperature": T}} mà scorer đọc
MANIFEST_FILE = "manifest.json"
POINTER_FILE = "active.json"
_ID_RE = re.compile(r"tfidf-[0-9a-f]{12}")


class BundleError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_bundle(registry_dir: Path, bundle_id: str, model, temperature: float, manifest: dict) -> Path:
    """Ghi vào thư mục tạm rồi đổi tên, nên không bao giờ có gói ghi dở mang tên thật."""
    registry_dir = Path(registry_dir)
    target = registry_dir / bundle_id
    if target.exists():
        raise BundleError(f"gói {bundle_id} đã tồn tại")
    registry_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=registry_dir))
    try:
        joblib.dump(model, tmp / MODEL_FILE)
        (tmp / CALIBRATION_FILE).write_bytes(json.dumps({"metrics": {"temperature": temperature}}).encode("utf-8"))
        full = {**manifest, "id": bundle_id, "model_sha256": sha256_file(tmp / MODEL_FILE),
                "calibration_sha256": sha256_file(tmp / CALIBRATION_FILE)}
        (tmp / MANIFEST_FILE).write_bytes(json.dumps(full, ensure_ascii=False, indent=2).encode("utf-8"))
        tmp.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


def verify_bundle(path: Path) -> dict:
    """Trả manifest nếu gói đủ file và đúng checksum."""
    path = Path(path)
    try:
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest["id"] != path.name:
            raise BundleError(f"manifest ghi id {manifest['id']!r} khác tên thư mục {path.name!r}")
        for name, key in ((MODEL_FILE, "model_sha256"), (CALIBRATION_FILE, "calibration_sha256")):
            if sha256_file(path / name) != manifest[key]:
                raise BundleError(f"{path.name}/{name} sai sha256")
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise BundleError(f"gói {path.name} hỏng hoặc thiếu file: {type(e).__name__}") from e
    return manifest


def bundle_path(registry_dir: Path, bundle_id: str) -> Path:
    """Chỉ nhận id đúng dạng, nên không thể thoát khỏi thư mục registry."""
    if not isinstance(bundle_id, str) or not _ID_RE.fullmatch(bundle_id):
        raise BundleError(f"id gói không hợp lệ: {bundle_id!r}")
    return Path(registry_dir) / bundle_id


def _read_pointer(registry_dir: Path) -> dict:
    path = Path(registry_dir) / POINTER_FILE
    if not path.exists():
        return {"active": None, "history": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for value in (data["active"], *[h["active"] for h in data["history"]]):
            if value is not None:
                bundle_path(registry_dir, value)
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise BundleError(f"con trỏ {POINTER_FILE} hỏng: {type(e).__name__}") from e
    return data


def _write_pointer(registry_dir: Path, data: dict) -> None:
    path = Path(registry_dir) / POINTER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(json.dumps(data, indent=2).encode("utf-8"))
    os.replace(tmp, path)  # thay nguyên tử


def active_id(registry_dir: Path) -> str | None:
    return _read_pointer(registry_dir)["active"]


def activate(registry_dir: Path, bundle_id: str) -> None:
    verify_bundle(bundle_path(registry_dir, bundle_id))
    data = _read_pointer(registry_dir)
    data["history"].append({"active": data["active"], "replaced_at": datetime.now(timezone.utc).isoformat()})
    data["active"] = bundle_id
    _write_pointer(registry_dir, data)


def rollback(registry_dir: Path) -> str | None:
    """Quay về bản trước đó (None = mô hình mặc định). Gói đích phải còn nguyên vẹn."""
    data = _read_pointer(registry_dir)
    if not data["history"]:
        raise BundleError("không có gì để rollback")
    previous = data["history"].pop()["active"]
    if previous is not None:
        verify_bundle(bundle_path(registry_dir, previous))
    data["active"] = previous
    _write_pointer(registry_dir, data)
    return previous
