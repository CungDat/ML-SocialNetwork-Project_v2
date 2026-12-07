"""/health không cần token nên không được lộ đường dẫn hay nội dung lỗi của mô hình hỏng."""
from __future__ import annotations

from src.newsfeed import live_registry


def test_a_broken_promoted_model_is_reported_without_internal_detail(tmp_path):
    (tmp_path / "active.json").write_text('{"active": "khong-co"}', encoding="utf-8")
    model, bundle_id, error = live_registry.load_active_model(tmp_path)
    assert model is None and bundle_id == "khong-co"
    assert error == "LiveRegistryError"
