"""Test phần không cần tải mô hình: tách từ và cấu hình PhoBERT."""
import pytest

from src.common.config import load_config
from src.moderation.train_phobert import segment_texts


def test_segment_joins_multiword_with_underscore():
    out = segment_texts(["sinh viên đại học"])
    assert len(out) == 1
    assert "sinh_viên" in out[0]


def test_segment_keeps_empty_text_empty():
    assert segment_texts(["", "   "]) == ["", ""]


def test_config_consistency():
    cfg = load_config("phobert")
    assert cfg["dataset"] == "vihos"
    assert cfg["segmenter"] == "underthesea"
    assert cfg["train"]["max_len"] <= 256
    assert cfg["smoke"]["max_steps"] == 50
    assert cfg["output"]["checkpoint_dir"].startswith("models/")


def test_smoke_report_not_reportable_name():
    # Báo cáo smoke phải nằm ở tên riêng để không lẫn với số liệu thật.
    cfg = load_config("phobert")
    assert cfg["output"]["smoke_report_name"] != cfg["output"]["report_name"]
