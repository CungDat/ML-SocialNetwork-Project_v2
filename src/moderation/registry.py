"""Gói mô hình: thư mục <registry>/<id>/ gồm mô hình, nhiệt độ hiệu chỉnh và manifest có sha256.

Gói không bao giờ bị ghi đè. Việc chọn bản đang dùng (promote) thuộc slice 4.3, không làm ở đây.
joblib là pickle: chỉ nạp gói do chính dự án tạo trong registry của mình.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import joblib

MODEL_FILE = "model.joblib"
CALIBRATION_FILE = "calibration.json"   # cùng dạng {"metrics": {"temperature": T}} mà scorer đọc
MANIFEST_FILE = "manifest.json"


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
