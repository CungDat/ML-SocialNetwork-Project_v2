"""Service mặc định dùng PhoBERT; Docker (chưa có torch) và công cụ promote vẫn ở TF-IDF."""
from __future__ import annotations

import pytest
import yaml

pytest.importorskip("fastapi", reason="cần requirements-service.txt")

from src.common.config import ROOT, load_config  # noqa: E402
from services.moderation import factory  # noqa: E402


def test_default_service_scorer_is_phobert():
    assert load_config("service")["scorer"]["kind"] == "phobert"


def test_environment_can_override_the_scorer_kind(monkeypatch):
    monkeypatch.delenv("MODERATION_SCORER_KIND", raising=False)
    assert factory.service_config()["scorer"]["kind"] == "phobert"
    monkeypatch.setenv("MODERATION_SCORER_KIND", "tfidf")
    assert factory.service_config()["scorer"]["kind"] == "tfidf"
    assert load_config("service")["scorer"]["kind"] == "phobert"  # không ghi vào cấu hình
    monkeypatch.setenv("MODERATION_SCORER_KIND", "")
    assert factory.service_config()["scorer"]["kind"] == "phobert"


def test_unknown_scorer_kind_stops_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERATION_SCORER_KIND", "phobret")
    with pytest.raises(ValueError, match="scorer.kind"):
        factory.build_service(db_path=tmp_path / "m.sqlite3")


def test_docker_stays_on_tfidf_until_the_image_has_torch():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    env = compose["services"]["moderation"]["environment"]
    assert env["MODERATION_SCORER_KIND"] == "${MODERATION_SCORER_KIND:-tfidf}"


def test_quality_gate_checks_the_model_the_service_uses():
    assert load_config("quality")["gate"]["model"] == load_config("service")["scorer"]["kind"]
