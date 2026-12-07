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
    # `moderation` không có profile nên `--profile phobert up` chạy cả hai: cổng và DB phải tách nhau
    assert svc["ports"] == ["127.0.0.1:8002:8000"]
    assert svc["ports"][0].split(":")[1] != compose["moderation"]["ports"][0].split(":")[1]
    assert svc["environment"]["MODERATION_SCORER_KIND"] == "${MODERATION_SCORER_KIND:-phobert}"
    assert svc["environment"]["MODERATOR_TOKEN"] == "${MODERATOR_TOKEN:-}"
    vols = svc["volumes"]
    assert "./models:/app/models:ro" in vols and "./results:/app/results:ro" in vols
    assert any(v.startswith("moderation-phobert-db:/app/var") for v in vols)


def test_moderation_scorer_kind_env_overrides_and_rejects_unknown_value(monkeypatch):
    from services.moderation.factory import service_config

    monkeypatch.setenv("MODERATION_SCORER_KIND", "tfidf")
    assert service_config()["scorer"]["kind"] == "tfidf"
    monkeypatch.setenv("MODERATION_SCORER_KIND", "phobert")
    assert service_config()["scorer"]["kind"] == "phobert"
    monkeypatch.setenv("MODERATION_SCORER_KIND", "invalid_kind")
    with pytest.raises(ValueError, match="scorer.kind"):
        service_config()


# --- Mục 3: Xuất ONNX (script + scorer onnx, không đổi mặc định) ----------------


def test_onnx_config_keeps_default_kind_and_factory_never_falls_back_to_tfidf(tmp_path, monkeypatch):
    from services.moderation.factory import load_scorer, service_config

    cfg = load_config("service")
    assert cfg["scorer"]["kind"] == "phobert", "không được đổi scorer.kind mặc định"
    assert "onnx" in cfg["scorer"]

    monkeypatch.setenv("MODERATION_SCORER_KIND", "onnx")
    assert service_config()["scorer"]["kind"] == "onnx"

    onnx_cfg = copy.deepcopy(cfg)
    onnx_cfg["scorer"]["kind"] = "onnx"
    onnx_cfg["scorer"]["onnx"]["model_path"] = str(tmp_path / "missing.onnx")
    assert load_scorer(onnx_cfg) is None


def test_onnx_scorer_dynamic_padding_sha256_and_interface_without_ort(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("underthesea")
    import hashlib
    import numpy as np

    from services.moderation.onnx_scorer import OnnxPhoBertScorer

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "chào", "bạn", "đồ", "ngốc"]
    (tok_dir / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(str(tok_dir / "vocab.txt"), do_lower_case=False).save_pretrained(tok_dir)
    tok = transformers.AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)

    seen_feeds: list[dict] = []

    class _Input:
        def __init__(self, name):
            self.name = name

    class FakeSession:
        def get_inputs(self):
            return [_Input("input_ids"), _Input("attention_mask")]

        def run(self, _outputs, feed):
            seen_feeds.append({k: v.copy() for k, v in feed.items()})
            return [np.array([[0.2, 1.7]], dtype=np.float32)]

    scorer = OnnxPhoBertScorer(
        tokenizer=tok, session=FakeSession(), temperature=1.5, model_version="onnx_tiny",
        model_sha256="b" * 64, preprocess_cfg=load_config("data")["preprocess"],
        segmenter="underthesea", max_len=64,
    )
    p = scorer.score("chào bạn")
    want = float(1.0 / (1.0 + np.exp(-(1.7 - 0.2) / 1.5)))
    assert p == pytest.approx(want, abs=1e-6)
    assert len(seen_feeds) == 1
    feed = seen_feeds[0]
    assert set(feed) == {"input_ids", "attention_mask"}
    assert feed["input_ids"].dtype == np.int64 and feed["attention_mask"].dtype == np.int64
    assert feed["input_ids"].shape[1] < 10 < 64, "phải pad theo độ dài thật, không pad tới max_len=64"

    # Kiểm tra sha256 từ chối file sai tiền tố (khi có onnxruntime giả)
    fake_onnx = tmp_path / "m.onnx"
    fake_onnx.write_bytes(b"fake-onnx-bytes")
    real_sha = hashlib.sha256(b"fake-onnx-bytes").hexdigest()
    cal = tmp_path / "cal.json"
    cal.write_text('{"metrics": {"temperature": 1.2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        OnnxPhoBertScorer.load(
            model_path=fake_onnx, tokenizer_dir=tok_dir, calibration_path=cal,
            model_version="onnx_tiny", preprocess_cfg=load_config("data")["preprocess"],
            bounds=(0.05, 20.0), segmenter="underthesea", max_len=64,
            expected_sha256_prefix="0" * 12 if not real_sha.startswith("0" * 12) else "1" * 12,
        )


def test_export_onnx_script_lazy_imports_and_compare_scorers():
    import scripts.export_onnx as export_onnx

    ticks = iter([0.0, 0.010, 0.020, 0.030, 0.040, 0.050,   # ref: 10ms each (1 warmup + 2 measured)
                  0.100, 0.105, 0.110, 0.115, 0.120, 0.125])  # cand: 5ms each (1 warmup + 2 measured)

    class Ref:
        def score(self, t):
            return 0.8 if "a" in t else 0.2

    class Cand:
        def score(self, t):
            return 0.78 if "a" in t else 0.21

    m = export_onnx.compare_scorers(Ref(), Cand(), ["a1", "b1", "a2"], warmup=1, clock=lambda: next(ticks))
    assert m["n"] == 2 and m["warmup"] == 1
    assert m["score_diff"]["max_abs_diff"] == pytest.approx(0.02)
    assert m["score_diff"]["mean_abs_diff"] == pytest.approx(0.015)
    assert m["score_diff"]["sign_agreement_at_0.5"] == 1.0
    assert m["ref_latency_ms"]["p50"] == pytest.approx(10.0)
    assert m["cand_latency_ms"]["p50"] == pytest.approx(5.0)
    assert m["speedup_p50"] == pytest.approx(2.0)


def test_export_onnx_and_int8_end_to_end_on_tiny_model(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("underthesea")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    import scripts.export_onnx as export_onnx
    from services.moderation.onnx_scorer import OnnxPhoBertScorer
    from services.moderation.phobert_scorer import PhoBertScorer

    model_dir = tmp_path / "tiny_model"
    model_dir.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "đồ", "ngốc", "trời", "đẹp", "chào", "bạn"]
    (model_dir / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(str(model_dir / "vocab.txt"), do_lower_case=False).save_pretrained(model_dir)
    torch.manual_seed(0)
    cfg = transformers.BertConfig(
        vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, num_labels=2,
    )
    transformers.BertForSequenceClassification(cfg).save_pretrained(model_dir)
    cal = tmp_path / "cal.json"
    cal.write_text('{"metrics": {"temperature": 1.3}}', encoding="utf-8")

    fp32_path = export_onnx.export_fp32_onnx(model_dir, tmp_path / "out" / "model_fp32.onnx", max_len=32)
    int8_path = export_onnx.quantize_int8_onnx(fp32_path, tmp_path / "out" / "model_int8.onnx")
    assert fp32_path.exists() and int8_path.exists()

    pre = load_config("data")["preprocess"]
    ref = PhoBertScorer.load(model_dir, cal, "tiny_pt", pre, (0.05, 20.0), "underthesea", 32, None)
    onnx_fp32 = OnnxPhoBertScorer.load(fp32_path, model_dir, cal, "tiny_fp32", pre, (0.05, 20.0), "underthesea", 32, None)
    onnx_int8 = OnnxPhoBertScorer.load(int8_path, model_dir, cal, "tiny_int8", pre, (0.05, 20.0), "underthesea", 32, None)

    for text in ("chào bạn", "đồ ngốc trời đẹp"):
        assert onnx_fp32.score(text) == pytest.approx(ref.score(text), abs=1e-5)
        assert 0.0 <= onnx_int8.score(text) <= 1.0


