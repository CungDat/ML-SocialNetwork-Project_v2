"""Slice 4.1: xuất nhãn moderator. Mọi văn bản ở đây là dữ liệu giả cho test."""
import copy
import hashlib
import json
import secrets

import pandas as pd
import pytest

from src.common.config import load_config
from src.data.preprocess import dedup_key, loose_key
from src.moderation.feedback import build_feedback, forbidden_keys, validate_feedback_config
from tests.test_service_core import FakeScorer, make

CFG = load_config("feedback")
DATA = load_config("data")


def row(case_id, text, label, moderator="mod_an", at=None, action=None):
    return {"case_id": case_id, "text": text, "label": label,
            "action": action or ("ALLOW" if label == "CLEAN" else "REMOVE"), "moderator_id": moderator,
            "reviewed_at": float(at if at is not None else case_id),
            "machine_action": "REVIEW", "machine_label": "OFFENSIVE", "machine_degraded": False,
            "machine_p_toxic": 0.95}


def build(rows, exact=(), loose=(), demo=False):
    return build_feedback(rows, CFG, DATA, set(exact), set(loose), demo=demo)


def adds_up(s):
    return s["n_input"] == s["n_output"] + sum(v for k, v in s.items() if k.startswith("n_dropped"))


def test_labels_become_binary_and_keep_the_original():
    df, s = build([row(1, "câu lành một", "CLEAN"), row(2, "câu tục hai", "OFFENSIVE"),
                   row(3, "câu ghét ba", "HATE")])
    assert df["label"].tolist() == [0, 1, 1]
    assert df["moderation_label"].tolist() == ["CLEAN", "OFFENSIVE", "HATE"]
    assert set(df["source"]) == {"feedback"} and {"_key", "_loose_key", "case_id", "reviewed_at"} <= set(df.columns)
    assert "moderator_id" not in df.columns
    assert s["n_output"] == 3 and adds_up(s) and s["label_counts"] == {"CLEAN": 1, "HATE": 1, "OFFENSIVE": 1}
    assert s["machine_action_counts"] == {"REVIEW": 3}


@pytest.mark.parametrize("who", ["demo", "smoke", " Demo ", "BENCH", "test"])
def test_trial_moderators_are_excluded(who):
    df, s = build([row(1, "câu một nhé", "CLEAN", moderator=who), row(2, "câu hai nhé", "CLEAN")])
    assert df["case_id"].tolist() == [2] and s["n_dropped_trial_moderator"] == 1 and adds_up(s)


def test_demo_mode_keeps_trial_reviews_and_says_so():
    df, s = build([row(1, "câu một nhé", "CLEAN", moderator="demo")], demo=True)
    assert len(df) == 1 and s["demo"] is True


def test_text_is_cleaned_like_training_data():
    df, _ = build([row(1, "Chào @an  xem http://x.vn ngooooo", "CLEAN")])
    assert df["text"].iloc[0] == "Chào xem ngoo"


def test_unusable_text_is_dropped():
    df, s = build([row(1, "http://x.vn", "CLEAN"), row(2, "a", "CLEAN"), row(3, "ổn mà", "CLEAN")])
    assert df["case_id"].tolist() == [3] and s["n_dropped_length"] == 2 and adds_up(s)


@pytest.mark.parametrize("variant", ["Câu Đã Có!!!", "cau da co", "câu đã   có @ai"])
def test_nothing_overlapping_evaluation_sets_gets_through(variant):
    held = "câu đã có"
    df, s = build([row(1, variant, "OFFENSIVE"), row(2, "câu mới hẳn", "CLEAN")],
                  exact={dedup_key(held, DATA["preprocess"])}, loose={loose_key(held, DATA["preprocess"])})
    assert df["case_id"].tolist() == [2] and s["n_dropped_eval_overlap"] == 1 and adds_up(s)


def test_conflicting_binary_labels_drop_the_whole_group():
    df, s = build([row(1, "cùng một câu", "CLEAN"), row(2, "Cùng một câu!", "HATE"), row(3, "câu khác", "CLEAN")])
    assert df["case_id"].tolist() == [3]
    assert s["n_conflict_groups"] == 1 and s["n_dropped_conflict_rows"] == 2 and adds_up(s)


def test_duplicates_keep_the_latest_review():
    df, s = build([row(1, "câu lặp lại", "OFFENSIVE", at=50), row(2, "câu lặp lại!", "HATE", at=10)])
    assert df["case_id"].tolist() == [1] and df["moderation_label"].tolist() == ["OFFENSIVE"]
    assert s["n_dropped_duplicates"] == 1 and adds_up(s)


def test_empty_input_gives_empty_frame_with_columns():
    df, s = build([])
    assert len(df) == 0 and "label" in df.columns and s["n_output"] == 0 and adds_up(s)


@pytest.mark.parametrize("bad", [row(1, "abc def", "NOPE"), {"case_id": 1, "text": "abc"}])
def test_malformed_rows_are_an_error_not_a_guess(bad):
    with pytest.raises(ValueError):
        build([bad])


def test_config_labels_must_cover_the_policy():
    from src.moderation.policy import load_policy

    validate_feedback_config(CFG, load_policy())
    broken = copy.deepcopy(CFG)
    broken["binary_label"].pop("HATE")
    with pytest.raises(ValueError):
        validate_feedback_config(broken, load_policy())
    broken = copy.deepcopy(CFG)
    broken["binary_label"]["CLEAN"] = 1
    with pytest.raises(ValueError):
        validate_feedback_config(broken, load_policy())


def test_forbidden_keys_cover_val_test_and_gold_files(tmp_path):
    splits = {name: pd.DataFrame({"text": [f"câu {name}"], "_key": [f"k_{name}"], "_loose_key": [f"l_{name}"]})
              for name in ("train", "val", "test")}
    gold = tmp_path / "gold_test.csv"
    pd.DataFrame({"id": ["1"], "text": ["Câu Vàng"]}).to_csv(gold, index=False, encoding="utf-8")
    exact, loose, sources = forbidden_keys(splits, [gold, tmp_path / "missing.csv"], "text", DATA["preprocess"])
    assert {"k_val", "k_test"} <= exact and "k_train" not in exact
    assert dedup_key("câu vàng", DATA["preprocess"]) in exact and loose_key("câu vàng", DATA["preprocess"]) in loose
    assert sources == ["vihos_val", "vihos_test", "gold_test.csv"]


def test_gold_file_without_text_column_stops_the_export(tmp_path):
    pd.DataFrame({"noi_dung": ["x"]}).to_csv(tmp_path / "g.csv", index=False, encoding="utf-8")
    with pytest.raises(ValueError):
        forbidden_keys({"val": pd.DataFrame(columns=["_key", "_loose_key"]),
                        "test": pd.DataFrame(columns=["_key", "_loose_key"])},
                       [tmp_path / "g.csv"], "text", DATA["preprocess"])


# --- API + script ----------------------------------------------------------------

fastapi = pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402
from scripts import export_labels  # noqa: E402
from services.moderation.app import create_app  # noqa: E402

TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def reviewed_service(tmp_path, n=5, moderator="mod_an"):
    svc = make(tmp_path, FakeScorer(0.97))
    for i in range(n):
        cid = svc.moderate(f"c{i}", f"nội dung số {i} đây")["case_id"]
        svc.review(cid, "REMOVE", "OFFENSIVE", "lý do kín", moderator)
    svc.moderate("chua_duyet", "câu chưa ai duyệt")
    return svc, TestClient(create_app(svc, TOKEN))


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer sai"}])
def test_export_endpoint_needs_the_token(tmp_path, headers):
    _, client = reviewed_service(tmp_path)
    r = client.get("/export/labels", headers=headers)
    assert r.status_code == 401 and "nội dung" not in r.text


def test_export_endpoint_pages_through_reviews_only(tmp_path):
    _, client = reviewed_service(tmp_path)
    first = client.get("/export/labels?limit=2", headers=AUTH).json()
    assert len(first["items"]) == 2 and first["next_after"] is not None
    item = first["items"][0]
    assert set(item) == {"review_id", "case_id", "text", "label", "action", "moderator_id", "reviewed_at",
                         "machine_action", "machine_label", "machine_degraded", "machine_p_toxic"}
    rest, after = [], first["next_after"]
    while after is not None:
        page = client.get(f"/export/labels?limit=2&after={after}", headers=AUTH).json()
        rest += page["items"]
        after = page["next_after"]
    assert len(first["items"] + rest) == 5
    assert "lý do kín" not in json.dumps(first, ensure_ascii=False)
    for bad in ("limit=0", "limit=100000", "after=-1", "after=x"):
        assert client.get(f"/export/labels?{bad}", headers=AUTH).status_code == 422, bad


def test_machine_columns_show_the_decision_in_force_at_review_time(tmp_path):
    svc, client = reviewed_service(tmp_path, n=1)
    item = client.get("/export/labels", headers=AUTH).json()["items"][0]
    assert item["machine_action"] == "REVIEW" and item["machine_p_toxic"] == pytest.approx(0.97)


def run_export(tmp_path, client, monkeypatch, demo=False):
    reports = {}
    monkeypatch.setattr(export_labels, "write_report", lambda n, m, meta: reports.update(name=n, m=m, meta=meta))
    empty = pd.DataFrame(columns=["_key", "_loose_key"])
    monkeypatch.setattr(export_labels, "build_vihos_splits", lambda: ({"val": empty, "test": empty}, {}))
    monkeypatch.setattr(export_labels, "gold_files", lambda: [])
    path = export_labels.export(client, TOKEN, tmp_path / "out", demo=demo)
    return path, reports


def test_script_writes_dataset_manifest_and_report(tmp_path, monkeypatch):
    _, client = reviewed_service(tmp_path)
    path, reports = run_export(tmp_path, client, monkeypatch)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5 and lines[0]["label"] == 1 and lines[0]["source"] == "feedback"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["demo"] is False and manifest["stats"]["n_output"] == 5 and "selection_bias" in manifest
    assert reports["name"] == "feedback_export" and reports["meta"]["synthetic"] is False
    assert "nội dung số" not in json.dumps(reports, ensure_ascii=False)
    assert TOKEN not in path.read_text(encoding="utf-8") + json.dumps(manifest)


def test_demo_export_is_marked_synthetic(tmp_path, monkeypatch):
    _, client = reviewed_service(tmp_path, moderator="demo")
    path, reports = run_export(tmp_path, client, monkeypatch, demo=True)
    assert "demo" in path.name and reports["meta"]["synthetic"] is True
    assert json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))["demo"] is True


def test_two_exports_never_overwrite_each_other(tmp_path, monkeypatch):
    _, client = reviewed_service(tmp_path)
    a, _ = run_export(tmp_path, client, monkeypatch)
    b, _ = run_export(tmp_path, client, monkeypatch)
    assert a != b and a.exists() and b.exists()


def test_script_fails_on_bad_token_and_writes_nothing(tmp_path, monkeypatch):
    _, client = reviewed_service(tmp_path)
    monkeypatch.setattr(export_labels, "write_report", lambda *a, **k: pytest.fail("không được ghi báo cáo"))
    with pytest.raises(export_labels.ExportFailed, match="401"):
        export_labels.export(client, "sai" * 10, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_feedback_output_is_git_ignored():
    from src.common.config import ROOT

    assert CFG["output_dir"].startswith("data/processed/")
    assert "data/processed/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
