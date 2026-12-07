"""Đợt 2: giới hạn tần suất, Docker PhoBERT, xuất ONNX + scorer onnx. Dữ liệu giả cho test."""
from __future__ import annotations

import copy
import secrets

import pytest

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402

from src.common.config import ROOT, load_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402
from services.moderation.app import create_app  # noqa: E402
from services.moderation.service import validate_service_config  # noqa: E402
from services.moderation.store import Store  # noqa: E402
from tests.test_service_core import FakeScorer, make  # noqa: E402

MOD_TOKEN = secrets.token_hex(16)
MOD_AUTH = {"Authorization": f"Bearer {MOD_TOKEN}"}


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _rl_cfg(**overrides):
    cfg = copy.deepcopy(load_config("service"))
    cfg["rate_limit"].update(enabled=True, window_s=60, ip_max_requests=10, actor_max_requests=2, max_keys=100)
    cfg["rate_limit"].update(overrides)
    return cfg


def _client(tmp_path, cfg=None, p=0.1, clock=None):
    clock = clock or Clock()
    svc = make(tmp_path, FakeScorer(p), cfg=cfg, store=Store(tmp_path / "m.sqlite3", clock=clock))
    app = create_app(svc, MOD_TOKEN, rate_limit_clock=clock)
    return TestClient(app), svc, clock


# --- Mục 1: Giới hạn tần suất ---------------------------------------------------


def test_rate_limit_disabled_by_default_in_shipped_config(tmp_path):
    cfg = load_config("service")
    assert cfg["rate_limit"]["enabled"] is False
    client, svc, _ = _client(tmp_path, cfg=cfg)
    for i in range(15):
        assert client.post("/moderate", json={"content_id": f"c{i}", "text": "chào", "author_id": "u1"}).status_code == 200
    assert svc.store.count("moderation_cases") == 15


def test_rate_limit_enforces_ip_and_returns_429_with_retry_after_then_recovers(tmp_path):
    clock = Clock(1000.0)
    cfg = _rl_cfg(window_s=60, ip_max_requests=2, actor_max_requests=10)
    client, svc, _ = _client(tmp_path, cfg=cfg, clock=clock)

    assert client.post("/moderate", json={"content_id": "c1", "text": "chào"}).status_code == 200
    clock.t += 10.0
    assert client.post("/events", json={"content_id": "e1", "text": "chào"}).status_code == 202

    # Request thứ 3 từ cùng IP bị chặn 429 kèm Retry-After và không ghi DB
    blocked = client.post("/moderate", json={"content_id": "c3", "text": "bị chặn"})
    assert blocked.status_code == 429
    retry_after = int(blocked.headers["Retry-After"])
    assert 49 <= retry_after <= 51
    assert "bị chặn" not in blocked.text
    assert svc.store.count("moderation_cases") == 2

    # /health, /metrics và endpoint moderator không bị chặn bởi rate limit
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/queue", headers=MOD_AUTH).status_code == 200

    # Hết cửa sổ -> cho phép lại
    clock.t += 51.0
    assert client.post("/moderate", json={"content_id": "c3", "text": "cho qua"}).status_code == 200


def test_rate_limit_enforces_author_id_and_reporter_id_and_appeal(tmp_path):
    clock = Clock(2000.0)
    cfg = _rl_cfg(window_s=60, ip_max_requests=20, actor_max_requests=2)
    client, svc, _ = _client(tmp_path, cfg=cfg, p=0.96, clock=clock)

    # Cùng author_id bị chặn ở lần thứ 3, nhưng author_id khác vẫn qua
    c1 = client.post("/moderate", json={"content_id": "a1", "text": "chào 1", "author_id": "u1"})
    c2 = client.post("/events", json={"content_id": "a2", "text": "chào 2", "author_id": "u1"})
    assert c1.status_code == 200 and c2.status_code == 202
    r_author = client.post("/moderate", json={"content_id": "a3", "text": "chào 3", "author_id": "u1"})
    assert r_author.status_code == 429 and int(r_author.headers["Retry-After"]) >= 1
    c_other = client.post("/moderate", json={"content_id": "b1", "text": "chào khác", "author_id": "u2"})
    assert c_other.status_code == 200

    # reporter_id bị chặn ở lần thứ 3; reporter_id khác vẫn báo cáo được
    cid1, cid2 = c1.json()["case_id"], c_other.json()["case_id"]
    c3 = client.post("/moderate", json={"content_id": "b2", "text": "chào 3", "author_id": "u3"}).json()["case_id"]
    assert client.post(f"/cases/{cid1}/report", json={"reporter_id": "rep1", "reason": "r"}).status_code == 201
    assert client.post(f"/cases/{cid2}/report", json={"reporter_id": "rep1", "reason": "r"}).status_code == 201
    r_rep = client.post(f"/cases/{c3}/report", json={"reporter_id": "rep1", "reason": "r"})
    assert r_rep.status_code == 429 and int(r_rep.headers["Retry-After"]) >= 1
    assert client.post(f"/cases/{c3}/report", json={"reporter_id": "rep2", "reason": "r"}).status_code == 201

    # /appeal chịu giới hạn theo IP
    svc.review(cid1, "REMOVE", "OFFENSIVE", "vi phạm", "mod1")
    svc.review(cid2, "REMOVE", "OFFENSIVE", "vi phạm", "mod1")
    cfg_appeal = _rl_cfg(window_s=60, ip_max_requests=1, actor_max_requests=10)
    app_client = TestClient(create_app(svc, MOD_TOKEN, rate_limit_clock=clock))
    # dùng cfg_appeal riêng
    svc.cfg = cfg_appeal
    app_client = TestClient(create_app(svc, MOD_TOKEN, rate_limit_clock=clock))
    assert app_client.post(f"/cases/{cid1}/appeal", json={"reason": "nhầm"}).status_code == 201
    r_app = app_client.post(f"/cases/{cid2}/appeal", json={"reason": "nhầm"}).status_code
    assert r_app == 429


def test_rate_limiter_bounds_memory_under_key_flood():
    from services.security import RateLimiter

    clock = Clock(100.0)
    limiter = RateLimiter(window_s=60.0, max_keys=50, clock=clock)
    for i in range(500):
        assert limiter.check([(f"ip:10.0.{i // 256}.{i % 256}", 5), (f"author:u{i}", 5)]) is None
    assert len(limiter._buckets) <= 50


@pytest.mark.parametrize("mutate", [
    lambda c: c["rate_limit"].update(enabled="false"),
    lambda c: c["rate_limit"].update(window_s=0),
    lambda c: c["rate_limit"].update(window_s=True),
    lambda c: c["rate_limit"].update(ip_max_requests=0),
    lambda c: c["rate_limit"].update(actor_max_requests=-1),
    lambda c: c["rate_limit"].update(max_keys=0),
])
def test_invalid_rate_limit_config_rejected(mutate):
    cfg = copy.deepcopy(load_config("service"))
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())


# --- Mục 2: Image Docker cho PhoBERT + profile compose phobert -------------------


def test_phobert_dockerfile_installs_cpu_torch_runs_non_root_and_keeps_default_slim():
    import yaml

    default_df = (ROOT / "services" / "moderation" / "Dockerfile").read_text(encoding="utf-8")
    for heavy in ("torch", "transformers", "underthesea"):
        assert heavy not in default_df, f"image mặc định không được phình ra với {heavy}"

    phobert_path = ROOT / "services" / "moderation" / "Dockerfile.phobert"
    assert phobert_path.exists(), "thiếu services/moderation/Dockerfile.phobert"
    text = phobert_path.read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in text
    assert "torch==" in text and "transformers==" in text and "underthesea==" in text
    assert "\nUSER app" in text and "COPY . " not in text
    assert "MODERATOR_TOKEN" not in text and "models/" not in text
    for part in ("COPY src ", "COPY services ", "COPY configs ", "requirements-service.txt", "create_default_app"):
        assert part in text, part

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert "moderation-phobert" in compose
    svc = compose["moderation-phobert"]
    assert svc["profiles"] == ["phobert"]
    assert svc["build"]["dockerfile"] == "services/moderation/Dockerfile.phobert"
    assert svc["ports"] == ["127.0.0.1:8000:8000"]
    assert svc["environment"]["MODERATION_SCORER_KIND"] == "${MODERATION_SCORER_KIND:-phobert}"
    assert svc["environment"]["MODERATOR_TOKEN"] == "${MODERATOR_TOKEN:-}"
    vols = svc["volumes"]
    assert "./models:/app/models:ro" in vols and "./results:/app/results:ro" in vols
    assert any(v.startswith("moderation-db:/app/var") for v in vols)


def test_moderation_scorer_kind_env_overrides_and_rejects_unknown_value(monkeypatch):
    from services.moderation.factory import service_config

    monkeypatch.setenv("MODERATION_SCORER_KIND", "tfidf")
    assert service_config()["scorer"]["kind"] == "tfidf"
    monkeypatch.setenv("MODERATION_SCORER_KIND", "phobert")
    assert service_config()["scorer"]["kind"] == "phobert"
    monkeypatch.setenv("MODERATION_SCORER_KIND", "invalid_kind")
    with pytest.raises(ValueError, match="scorer.kind"):
        service_config()

