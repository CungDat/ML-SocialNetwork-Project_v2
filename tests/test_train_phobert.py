"""Test phần không cần tải mô hình: tách từ, cấu hình và vòng huấn luyện trên mô hình giả."""
import json

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from src.common.config import ROOT, load_config  # noqa: E402
from src.moderation.train_phobert import SUPPORTED_SEGMENTERS, segment_texts, train  # noqa: E402


def test_segment_joins_multiword_with_underscore():
    out = segment_texts(["sinh viên đại học"])
    assert len(out) == 1 and "sinh_viên" in out[0]


def test_segment_keeps_empty_text_empty():
    assert segment_texts(["", "   "]) == ["", ""]


def test_segmenter_comes_from_config_and_unknown_is_rejected():
    cfg = load_config("phobert")
    assert cfg["segmenter"] in SUPPORTED_SEGMENTERS
    with pytest.raises(ValueError, match="segmenter"):
        segment_texts(["xin chào"], "khong_co")


def test_phobert_config_limits():
    cfg = load_config("phobert")
    assert cfg["train"]["max_len"] <= 256  # PhoBERT-base có 258 vị trí
    assert cfg["output"]["checkpoint_dir"].startswith("models/")
    assert cfg["output"]["smoke_report_name"] != cfg["output"]["report_name"]


class _TinyModel(torch.nn.Module):
    """Mô hình giả có giao diện giống HF: model(**batch).loss."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2)

    def forward(self, x, labels=None):
        logits = self.fc(x)
        loss = torch.nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return type("Out", (), {"loss": loss, "logits": logits})()


def _loader(n=8, bs=2):
    data = [{"x": torch.randn(2), "labels": torch.tensor(i % 2)} for i in range(n)]
    return DataLoader(data, batch_size=bs)


def _cfg(epochs=2):
    return {"train": {"lr": 1e-2, "weight_decay": 0.0, "warmup_ratio": 0.0, "grad_clip": 1.0,
                      "epochs": epochs, "fp16": True}}


def test_train_runs_exact_epochs_and_calls_callback_each_epoch():
    calls = []
    steps = train(_TinyModel(), _loader(), _cfg(epochs=3), torch.device("cpu"), None, 1,
                  on_epoch_end=lambda e, s: calls.append((e, s)))
    assert steps == 12 and calls == [(1, 4), (2, 8), (3, 12)]


def test_train_max_steps_loops_epochs_until_reached():
    calls = []
    steps = train(_TinyModel(), _loader(), _cfg(epochs=1), torch.device("cpu"), 10, 1,
                  on_epoch_end=lambda e, s: calls.append((e, s)))
    assert steps == 10
    assert calls[-1] == (3, 10)  # epoch cuối dừng giữa chừng vẫn được đánh giá


def test_train_is_deterministic_for_same_seed():
    def final_weight():
        torch.manual_seed(0)
        m = _TinyModel()
        train(m, _loader(), _cfg(), torch.device("cpu"), None, 7)
        return m.fc.weight.detach().clone()

    assert torch.allclose(final_weight(), final_weight())


def test_notebook_is_valid_json_and_has_no_hardcoded_repo_url():
    nb = json.loads((ROOT / "notebooks" / "colab_train_phobert.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "REPO_URL = ''" in code  # không bịa địa chỉ repo
    assert "src.moderation.train_phobert" in code
