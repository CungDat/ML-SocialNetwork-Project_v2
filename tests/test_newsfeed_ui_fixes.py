"""Lỗi tìm thấy khi bấm thử giao diện demo bảng tin trên trình duyệt (đợt 3)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from services.moderation.app import create_app as create_moderation_app
from services.newsfeed_ui import client as nf_client
from services.recommendation.app import create_app
from services.recommendation.service import RecommendationService
from src.common.config import ROOT, load_config
from src.moderation.policy import load_policy
from tests.test_batch3 import _tiny_world, _train_tiny_booster
from tests.test_service_core import FakeScorer, make


def test_two_different_sentences_on_the_same_post_are_both_moderated(tmp_path):
    http = TestClient(create_moderation_app(make(tmp_path, FakeScorer()), None))
    client = nf_client.NewsfeedClient(None, http)
    first = client.moderate_text("một câu", content_id="post-7")
    second = client.moderate_text("một câu khác hẳn", content_id="post-7")
    assert first["action"] and second["action"]
    client.moderate_text("một câu", content_id="post-7")  # gửi lại câu cũ vẫn được


def _app(monkeypatch, action):
    testing = pytest.importorskip("streamlit.testing.v1", reason="cần requirements-ui.txt")
    cfg, obs, _ = _tiny_world(seed=37)
    rec = TestClient(create_app(RecommendationService(obs, cfg, load_config("recommendation"),
                                                      _train_tiny_booster(cfg, obs))))

    class Fake(nf_client.NewsfeedClient):
        def moderate_text(self, text, content_id="demo-post"):
            return {"action": action, "label": "x", "p_toxic": 0.5}

    monkeypatch.setattr(nf_client, "make_client", lambda *a, **k: Fake(rec))
    at = testing.AppTest.from_file(str(ROOT / "services" / "newsfeed_ui" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("action", load_policy()["actions"])
def test_the_action_returned_by_moderation_is_the_one_applied(monkeypatch, action):
    at = _app(monkeypatch, action)
    at.selectbox(key="mod_action").select("DEMOTE" if action != "DEMOTE" else "REMOVE").run()
    at.text_area(key="mod_text").input("câu mẫu").run()
    at.button(key="btn_moderate").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="mod_action").value == action


def test_the_newest_feed_does_not_show_raw_timestamps_as_scores(monkeypatch):
    at = _app(monkeypatch, "ALLOW")
    lines = [str(t.value) for t in at.text]
    assert any("điểm:" in line for line in lines)
    assert not any("điểm:" in line and float(line.split("điểm:")[1].split()[0]) > 1000 for line in lines)
