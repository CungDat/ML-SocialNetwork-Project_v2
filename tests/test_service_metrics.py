"""Slice 3.5: /metrics và script đo độ trễ. Thời gian trong test là đồng hồ giả, không phải số đo."""
import copy

import pytest

from src.common.config import load_config
from src.moderation.policy import load_policy
from scripts import bench_latency
from tests.test_service_core import FakeScorer, make

pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402
from services.moderation.app import create_app  # noqa: E402


def lines(client):
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    out = {}
    for line in r.text.splitlines():
        if line and not line.startswith("#"):
            key, value = line.rsplit(" ", 1)
            assert key not in out, key
            out[key] = float(value)
    return out, r.text


def test_metrics_start_at_zero_for_every_series(tmp_path):
    m, _ = lines(TestClient(create_app(make(tmp_path, FakeScorer()), None)))
    for action in load_policy()["actions"]:
        for degraded in ("false", "true"):
            assert m[f'moderation_decisions_total{{action="{action}",degraded="{degraded}"}}'] == 0
    for status in ("pending", "closed", "open", "resolved"):
        assert m[f'moderation_cases{{status="{status}"}}'] == 0
    for status in ("pending", "processing", "done", "dead"):
        assert m[f'moderation_jobs{{status="{status}"}}'] == 0
    assert m["moderation_model_loaded"] == 1 and m["moderation_breaker_open"] == 0


def test_metrics_count_decisions_queue_reviews_and_jobs_without_leaking_content(tmp_path):
    scorer = FakeScorer(0.97)
    svc = make(tmp_path, scorer)
    client = TestClient(create_app(svc, None))
    a = svc.moderate("secret-id-1", "bí mật một")
    svc.moderate("secret-id-2", "bí mật hai")
    svc.review(a["case_id"], "REMOVE", "OFFENSIVE", "lý do kín", "mod-kin")
    scorer.p = RuntimeError("down")
    svc.moderate("secret-id-3", "đồ xyzzy")
    svc.enqueue("secret-id-4", "bí mật bốn")
    m, text = lines(client)
    assert m['moderation_decisions_total{action="REVIEW",degraded="false"}'] == 2
    assert m['moderation_decisions_total{action="REVIEW",degraded="true"}'] == 1
    assert m['moderation_cases{status="open"}'] == 2 and m['moderation_cases{status="pending"}'] == 1
    assert m['moderation_reviews_total{action="REMOVE"}'] == 1
    assert m['moderation_jobs{status="pending"}'] == 2
    for secret in ("secret-id", "bí mật", "xyzzy", "kín", "mod-kin"):
        assert secret not in text


def test_metrics_report_missing_model_and_open_breaker(tmp_path):
    svc = make(tmp_path, None)
    for _ in range(load_config("service")["breaker"]["failure_threshold"]):
        svc.breaker.failure()
    m, _ = lines(TestClient(create_app(svc, None)))
    assert m["moderation_model_loaded"] == 0 and m["moderation_breaker_open"] == 1


# --- đo độ trễ ------------------------------------------------------------------

class Ticks:
    """Mỗi cặp đọc đồng hồ cách nhau 1, 2, 3... ms."""

    def __init__(self):
        self.t, self.i = 0.0, 0

    def __call__(self):
        self.i += 1
        if self.i % 2 == 0:
            self.t += (self.i // 2) / 1000
        return self.t


def test_run_bench_excludes_warmup_and_summarises(tmp_path):
    svc = make(tmp_path, FakeScorer())
    client = TestClient(create_app(svc, None))
    texts = [f"câu số {i}" for i in range(10)]
    m = bench_latency.run_bench(client, texts, warmup=3, n=None, clock=Ticks())
    assert m["n"] == 10 and m["warmup"] == 3 and m["degraded"] == 0
    # 3 cặp đầu là warm-up (1..3 ms); đo được 4..13 ms
    assert m["latency_ms"]["min"] == pytest.approx(4) and m["latency_ms"]["max"] == pytest.approx(13)
    assert m["latency_ms"]["p50"] == pytest.approx(8.5) and m["latency_ms"]["mean"] == pytest.approx(8.5)
    assert set(m["latency_ms"]) == {"min", "mean", "p50", "p95", "p99", "max"}
    assert m["text_chars"]["max"] == len(texts[-1])
    assert svc.store.count("moderation_cases") == 13  # mỗi lần gửi là một nội dung mới


def test_run_bench_limits_n_and_can_be_repeated_on_the_same_database(tmp_path):
    svc = make(tmp_path, FakeScorer())
    client = TestClient(create_app(svc, None))
    for _ in range(2):
        assert bench_latency.run_bench(client, ["a b", "c d", "e f"], warmup=0, n=2)["n"] == 2
    assert svc.store.count("moderation_cases") == 4


@pytest.mark.parametrize("scorer", [None, FakeScorer(RuntimeError("down"))])
def test_run_bench_refuses_to_report_a_degraded_service(tmp_path, scorer):
    client = TestClient(create_app(make(tmp_path, scorer), None))
    with pytest.raises(bench_latency.BenchFailed, match="degraded"):
        bench_latency.run_bench(client, ["a b"], warmup=0, n=None)


@pytest.mark.parametrize("texts,warmup,n", [([], 0, None), (["a"], -1, None), (["a"], 0, 0)])
def test_run_bench_rejects_empty_measurements(tmp_path, texts, warmup, n):
    client = TestClient(create_app(make(tmp_path, FakeScorer()), None))
    with pytest.raises(ValueError):
        bench_latency.run_bench(client, texts, warmup=warmup, n=n)


def test_report_meta_describes_conditions_and_is_marked_real(monkeypatch):
    seen = {}
    monkeypatch.setattr(bench_latency, "write_report", lambda name, metrics, meta: seen.update(name=name, meta=meta))
    bench_latency.report({"n": 1}, label="docker", cfg=copy.deepcopy(load_config("service")))
    assert seen["name"] == "latency_service_docker"
    meta = seen["meta"]
    assert meta["synthetic"] is False and meta["dataset"] == "vihos" and meta["split"] == "test"
    for key in ("target", "concurrency", "cpu", "cpu_count", "python", "platform", "client_note"):
        assert key in meta, key


def test_latency_is_attributed_to_the_model_that_actually_answered(tmp_path, monkeypatch):
    client = TestClient(create_app(make(tmp_path, FakeScorer()), None))
    answered = client.post("/moderate", json={"content_id": "v", "text": "a b"}).json()["trace"]["model_version"]
    measured = bench_latency.run_bench(client, ["c d"], warmup=0, n=None)
    assert measured["model_version"] == answered
    seen = {}
    monkeypatch.setattr(bench_latency, "write_report", lambda name, metrics, meta: seen.update(meta=meta))
    bench_latency.report({**measured, "model_version": "phobert_vihos"}, label="local_phobert",
                         cfg=load_config("service"))
    assert seen["meta"]["model_version"] == "phobert_vihos"
    assert seen["meta"]["server_note"] == "tiến trình python trên máy client"


def test_phobert_measurement_does_not_overwrite_the_tfidf_one():
    assert bench_latency.default_label({"scorer": {"kind": "tfidf"}}) == "local"
    assert bench_latency.default_label({"scorer": {"kind": "phobert"}}) == "local_phobert"


@pytest.mark.parametrize("label", ["../x", "a b", ""])
def test_report_label_cannot_escape_results(label):
    with pytest.raises(ValueError):
        bench_latency.report({}, label=label, cfg=load_config("service"))
