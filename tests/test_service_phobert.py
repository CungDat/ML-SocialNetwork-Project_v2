"""Slice 3.6: scorer PhoBERT cho service. Dùng mô hình BERT tí hon trọng số ngẫu nhiên tạo tại chỗ (không tải gì)."""
import copy
import json

import numpy as np
import pytest

from src.common.config import load_config
from src.data.preprocess import normalize_text
from services.moderation.factory import load_scorer

torch = pytest.importorskip("torch", reason="cần requirements-train.txt")
transformers = pytest.importorskip("transformers")
pytest.importorskip("underthesea")

from services.moderation.phobert_scorer import PhoBertScorer  # noqa: E402
from src.moderation.train_phobert import segment_texts  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "đồ", "ngốc", "trời", "đẹp", "chào", "bạn", "ngoo"]
    (d / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(str(d / "vocab.txt"), do_lower_case=False).save_pretrained(d)
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=32, num_labels=2)
    transformers.BertForSequenceClassification(cfg).save_pretrained(d)
    (d / "cal.json").write_text(json.dumps({"metrics": {"temperature": 1.5}}), encoding="utf-8")
    return d


def load(d, **kw):
    args = dict(model_dir=d, calibration_path=d / "cal.json", model_version="tiny",
                preprocess_cfg=load_config("data")["preprocess"], bounds=(0.05, 20.0), segmenter="underthesea",
                max_len=32, expected_sha256_prefix=None)
    args.update(kw)
    return PhoBertScorer.load(**args)


def test_score_matches_a_manual_forward_pass_with_the_training_preprocessing(tiny):
    s = load(tiny)
    text = "Chào @an   bạn ngooooo http://x.vn"
    cleaned = normalize_text(text, load_config("data")["preprocess"])
    tok = transformers.AutoTokenizer.from_pretrained(tiny)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(tiny).eval()
    with torch.no_grad():
        z = model(**tok(segment_texts([cleaned], "underthesea"), truncation=True, max_length=32,
                        padding="max_length", return_tensors="pt")).logits[0].double()
    want = 1 / (1 + np.exp(-float(z[1] - z[0]) / 1.5))
    assert s.score(text) == pytest.approx(want, abs=1e-7) and s.temperature == 1.5
    assert len(s.model_sha256) == 64 and s.model_version == "tiny"
    assert s.score(text) == s.score(text) and 0 <= s.score("a " * 500) <= 1


def test_wrong_weights_are_refused(tiny):
    good = load(tiny).model_sha256
    assert load(tiny, expected_sha256_prefix=good[:12]).model_sha256 == good
    with pytest.raises(ValueError, match="sha256"):
        load(tiny, expected_sha256_prefix="0" * 12)


def phobert_cfg(**phobert):
    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"]["kind"] = "phobert"
    cfg["scorer"]["phobert"].update(phobert)
    return cfg


def test_factory_uses_phobert_when_configured_and_never_falls_back_to_tfidf(tiny, tmp_path):
    ok = load_scorer(phobert_cfg(model_dir=str(tiny), calibration=str(tiny / "cal.json"), expected_sha256_prefix=None))
    assert isinstance(ok, PhoBertScorer)
    assert load_scorer(phobert_cfg(model_dir=str(tmp_path / "missing"))) is None


def test_default_service_still_uses_tfidf_and_pins_the_trained_weights():
    s = load_config("service")["scorer"]
    assert s["kind"] == "tfidf" and s["phobert"]["expected_sha256_prefix"] == "894279f9d978711d"


def test_unknown_kind_is_rejected():
    from src.moderation.policy import load_policy
    from services.moderation.service import validate_service_config

    cfg = copy.deepcopy(load_config("service"))
    cfg["scorer"]["kind"] = "magic"
    with pytest.raises(ValueError):
        validate_service_config(cfg, load_policy())
