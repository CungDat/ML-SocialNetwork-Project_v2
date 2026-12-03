"""Slice 3.3: script demo end-to-end và cấu hình Docker. Không cần Docker để chạy test này."""
import secrets

import pytest
import yaml

from src.common.config import ROOT
from scripts.demo_e2e import DemoFailed, run_checks

TOKEN = secrets.token_hex(16)


def client_for(tmp_path, scorer, token=TOKEN):
    pytest.importorskip("fastapi", reason="cần requirements-service.txt")
    from fastapi.testclient import TestClient
    from services.moderation.app import create_app
    from tests.test_service_core import make

    return TestClient(create_app(make(tmp_path, scorer), token))


def toxic_aware_scorer():
    from tests.test_service_core import FakeScorer

    class S(FakeScorer):
        def score(self, text):
            return 0.99 if "ngu" in text else 0.02

    return S()


def test_demo_passes_against_a_working_service_and_can_be_rerun(tmp_path):
    client = client_for(tmp_path, toxic_aware_scorer())
    for _ in range(2):  # lần hai không đụng khóa idempotency của lần đầu
        lines = []
        run_checks(client, TOKEN, log=lines.append)
        assert any("OK" in line for line in lines)
        assert not any(TOKEN in line for line in lines)


@pytest.mark.parametrize("scorer_p,reason", [(0.02, "không bị can thiệp"), (None, "degraded")])
def test_demo_fails_loudly(tmp_path, scorer_p, reason):
    from tests.test_service_core import FakeScorer

    client = client_for(tmp_path, None if scorer_p is None else FakeScorer(scorer_p))
    with pytest.raises(DemoFailed, match=reason):
        run_checks(client, TOKEN, log=lambda _: None)


def test_demo_fails_with_wrong_token(tmp_path):
    client = client_for(tmp_path, toxic_aware_scorer())
    with pytest.raises(DemoFailed, match="401"):
        run_checks(client, "sai" * 10, log=lambda _: None)


# --- cấu hình Docker -------------------------------------------------------------

def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["moderation"]


def test_compose_exposes_only_on_localhost():
    assert compose()["ports"] == ["127.0.0.1:8000:8000"]


def test_compose_takes_token_from_environment_only():
    assert compose()["environment"]["MODERATOR_TOKEN"] == "${MODERATOR_TOKEN:-}"


def test_compose_mounts_artifacts_read_only_and_keeps_database_in_a_volume():
    vols = compose()["volumes"]
    assert "./models:/app/models:ro" in vols and "./results:/app/results:ro" in vols
    assert any(v.startswith("moderation-db:/app/var") for v in vols)


def test_build_context_is_an_allowlist():
    lines = [l.strip() for l in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    assert lines[0] == "**", "mặc định loại mọi thứ để dữ liệu và bí mật không lọt vào image"
    allowed = {l[1:] for l in lines if l.startswith("!")}
    assert allowed == {"requirements.txt", "requirements-service.txt", "requirements-newsfeed.txt",
                       "src/**", "services/**", "configs/**"}
    assert "**/__pycache__" in lines


def test_dockerfile_runs_unprivileged_and_copies_what_the_service_imports():
    text = (ROOT / "services" / "moderation" / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER app" in text and "COPY . " not in text
    for part in ("COPY src ", "COPY services ", "COPY configs ", "requirements-service.txt"):
        assert part in text, part
    assert "create_default_app" in text and "MODERATOR_TOKEN" not in text
