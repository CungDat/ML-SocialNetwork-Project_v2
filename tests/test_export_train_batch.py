"""Nhãn người gán cho đợt train -> file phản hồi mà retrain đọc được (chỉ vào train)."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.export_train_batch import export_batch
from src.moderation import labeling
from src.moderation.retrain import load_feedback


def make_sheet(tmp_path, n=4):
    template = tmp_path / "to_label.csv"
    pd.DataFrame({"id": [f"t{i}" for i in range(n)], "text": [f"câu thử số {i} đủ dài" for i in range(n)]}).to_csv(
        template, index=False, encoding="utf-8")
    return template


def test_only_labelled_rows_are_exported_and_retrain_can_read_them(tmp_path):
    template = make_sheet(tmp_path)
    labeling.record(template, "a", "t0", "CLEAN", False, "")
    labeling.record(template, "a", "t2", "OFFENSIVE", False, "")

    path = export_batch(template, "a", tmp_path / "out")
    records, sources = load_feedback([path], demo=False)

    assert [(r["text"], r["moderation_label"]) for r in records] == [
        ("câu thử số 0 đủ dài", "CLEAN"), ("câu thử số 2 đủ dài", "OFFENSIVE")]
    assert all(isinstance(r["case_id"], int) and r["case_id"] < 0 for r in records)  # không đụng id moderator
    assert sources[0]["demo"] is False


def test_exporting_again_replaces_the_old_file_so_changed_labels_do_not_conflict(tmp_path):
    template = make_sheet(tmp_path)
    labeling.record(template, "a", "t0", "CLEAN", False, "")
    export_batch(template, "a", tmp_path / "out")
    labeling.record(template, "a", "t0", "HATE", False, "")

    path = export_batch(template, "a", tmp_path / "out")

    assert list((tmp_path / "out").glob("*.jsonl")) == [path]
    assert load_feedback([path], demo=False)[0][0]["moderation_label"] == "HATE"


def test_nothing_labelled_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="chưa"):
        export_batch(make_sheet(tmp_path), "a", tmp_path / "out")


def test_unknown_label_is_rejected(tmp_path):
    template = make_sheet(tmp_path)
    labeling.record(template, "a", "t0", "CLEAN", False, "")
    sheet_file = labeling.sheet_path(template, "a")
    sheet_file.write_text(sheet_file.read_text(encoding="utf-8").replace("CLEAN", "BAD"), encoding="utf-8")

    with pytest.raises(ValueError, match="BAD"):
        export_batch(template, "a", tmp_path / "out")
