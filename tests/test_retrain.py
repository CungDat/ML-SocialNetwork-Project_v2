"""Slice 4.2: retrain một lệnh và gói mô hình ứng viên. Dữ liệu ở đây là dữ liệu giả cho test."""
import copy
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.data.preprocess import dedup_key, loose_key, normalize_text
from src.moderation import registry
from src.moderation import retrain as retrain_module
from src.moderation.retrain import RetrainError, load_feedback, merge_training, run_retrain
from scripts import retrain as retrain_script

DATA = load_config("data")
PRE = DATA["preprocess"]
FB = load_config("feedback")


def frame(pairs):
    texts = [normalize_text(t, PRE) for t, _ in pairs]
    return pd.DataFrame({"text": texts, "label": [y for _, y in pairs], "source": "vihos",
                         "_key": [dedup_key(t, PRE) for t in texts],
                         "_loose_key": [loose_key(t, PRE) for t in texts]})


def splits():
    toxic = ["đồ ngốc", "ngốc quá đi", "câm mồm đi", "đồ óc heo", "cút ngay đi", "mày dốt quá"]
    clean = ["trời đẹp", "chào bạn nhé", "ăn cơm chưa", "hẹn gặp lại", "cảm ơn nhiều", "chúc ngủ ngon"]
    train = [(f"{t} số {i}", 1) for i in range(3) for t in toxic] + [(f"{t} số {i}", 0) for i in range(3) for t in clean]
    return {
        "train": frame(train),
        "val": frame([(f"{t} nhé val", 1) for t in toxic] + [(f"{t} nhé val", 0) for t in clean]),
        "test": frame([("câu kiểm tra độc", 1), ("câu kiểm tra lành", 0)]),
    }


def tiny_cfg():
    cfg = copy.deepcopy(load_config("tfidf"))
    for part in ("char", "word"):
        cfg["features"][part]["min_df"] = 1
    return cfg


def record(case_id, text, moderation_label, at=None):
    return {"case_id": case_id, "text": text, "label": 0 if moderation_label == "CLEAN" else 1,
            "moderation_label": moderation_label, "source": "feedback", "reviewed_at": float(at or case_id)}


def write_export(folder, name, records, demo=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))
    path.with_suffix(".manifest.json").write_text(json.dumps(
        {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "demo": demo}), encoding="utf-8")
    return path


def run(tmp_path, paths=(), demo=False, data=None, reg="reg", gold=()):
    return run_retrain(data or splits(), list(paths), list(gold), tmp_path / reg, demo=demo, tfidf_cfg=tiny_cfg())


@pytest.fixture(autouse=True)
def clean_code(monkeypatch):
    """Kết quả test không phụ thuộc việc repo đang có thay đổi chưa commit."""
    state = {"git_commit": "c" * 40, "git_dirty": False}
    monkeypatch.setattr(retrain_module, "git_info", lambda: dict(state))
    return state


@pytest.mark.parametrize("dirty", [True, None])
def test_uncommitted_code_never_reuses_a_bundle(tmp_path, clean_code, dirty):
    clean_code["git_dirty"] = dirty
    first, second = run(tmp_path), run(tmp_path)
    assert first["created"] and second["created"] and first["path"] != second["path"]


def test_new_commit_gives_a_new_bundle(tmp_path, clean_code):
    first = run(tmp_path)
    clean_code["git_commit"] = "d" * 40
    assert run(tmp_path)["path"] != first["path"]


# --- đọc file xuất -------------------------------------------------------------

def test_load_feedback_checks_checksum_and_manifest(tmp_path):
    p = write_export(tmp_path, "a", [record(1, "câu mới", "CLEAN")])
    records, sources = load_feedback([p], demo=False)
    assert len(records) == 1 and sources[0]["file"] == "a.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(RetrainError, match="sha256"):
        load_feedback([p], demo=False)
    p.with_suffix(".manifest.json").unlink()
    with pytest.raises(RetrainError, match="manifest"):
        load_feedback([p], demo=False)


def test_demo_export_needs_demo_flag(tmp_path):
    p = write_export(tmp_path, "d", [record(1, "câu mới", "CLEAN")], demo=True)
    with pytest.raises(RetrainError, match="demo"):
        load_feedback([p], demo=False)
    assert load_feedback([p], demo=True)[0]


# --- ghép dữ liệu --------------------------------------------------------------

def merge(records, data=None, on_conflict="feedback_wins", exact=(), loose=()):
    data = data or splits()
    cfg = {**FB, "on_train_conflict": on_conflict}
    exact = set(exact) | set(data["val"]["_key"]) | set(data["test"]["_key"])
    loose = set(loose) | set(data["val"]["_loose_key"]) | set(data["test"]["_loose_key"])
    return merge_training(data["train"], records, exact, loose, cfg, DATA)


def adds_up(s):
    return s["n_feedback_input"] == s["n_feedback_added"] + sum(
        v for k, v in s.items() if k.startswith("n_feedback_dropped"))


def test_new_feedback_is_appended_to_train_only():
    merged, s = merge([record(1, "câu phản hồi hoàn toàn mới", "HATE")])
    assert len(merged) == len(splits()["train"]) + 1 and s["n_feedback_added"] == 1 and adds_up(s)
    assert merged[merged["source"] == "feedback"]["label"].tolist() == [1]


@pytest.mark.parametrize("text", ["câu kiểm tra độc", "CAU KIEM TRA DOC!!", "đồ ngốc nhé val"])
def test_feedback_touching_val_or_test_is_rechecked_here(text):
    merged, s = merge([record(1, text, "CLEAN")])
    assert len(merged) == len(splits()["train"]) and s["n_feedback_dropped_eval_overlap"] == 1 and adds_up(s)


def test_labels_and_keys_are_recomputed_not_trusted():
    bad = {**record(1, "câu kiểm tra lành", "OFFENSIVE"), "label": 0, "_key": "khác", "_loose_key": "khác"}
    merged, s = merge([bad, {**record(2, "một câu lạ", "OFFENSIVE"), "label": 0}])
    assert s["n_feedback_dropped_eval_overlap"] == 1
    assert merged[merged["source"] == "feedback"]["label"].tolist() == [1]


def test_duplicates_and_conflicts_across_exports():
    merged, s = merge([record(1, "câu lặp", "OFFENSIVE"), record(1, "câu lặp", "OFFENSIVE"),
                       record(2, "câu cãi nhau", "CLEAN"), record(3, "câu cãi nhau", "HATE")])
    assert s["n_feedback_added"] == 1 and s["n_feedback_dropped_duplicates"] == 1
    assert s["n_feedback_dropped_conflict_rows"] == 2 and adds_up(s)


def test_feedback_matching_train_with_same_label_is_not_counted_twice():
    merged, s = merge([record(1, "đồ ngốc số 0", "OFFENSIVE")])
    assert len(merged) == len(splits()["train"]) and s["n_feedback_dropped_already_in_train"] == 1 and adds_up(s)


@pytest.mark.parametrize("mode,added,labels", [("feedback_wins", 1, [0]), ("drop_both", 0, [])])
def test_feedback_contradicting_train(mode, added, labels):
    merged, s = merge([record(1, "đồ ngốc số 0", "CLEAN")], on_conflict=mode)
    key = dedup_key("đồ ngốc số 0", PRE)
    assert merged[merged["_key"] == key]["label"].tolist() == labels
    assert s["n_train_conflicts"] == 1 and s["n_feedback_added"] == added and adds_up(s)


# --- retrain + gói -------------------------------------------------------------

def test_retrain_without_feedback_builds_a_verifiable_candidate(tmp_path):
    result = run(tmp_path)
    manifest = registry.verify_bundle(result["path"])
    assert result["created"] and manifest["id"] == result["path"].name
    assert manifest["data"]["n_feedback_added"] == 0 and manifest["demo"] is False
    m = result["metrics"]
    assert m["val"]["n"] == len(splits()["val"]) and m["temperature"] > 0 and "test" not in m
    assert "accuracy" not in m, "không để bảng so sánh nhặt nhầm kết quả val làm kết quả hệ thống"


def test_candidate_never_becomes_active_on_its_own(tmp_path):
    run(tmp_path)
    assert sorted(p.name for p in (tmp_path / "reg").iterdir() if p.is_file()) == []


def test_same_inputs_reuse_the_same_bundle(tmp_path):
    p = write_export(tmp_path / "fb", "a", [record(1, "câu phản hồi mới", "HATE")])
    first = run(tmp_path, [p])
    before = {f.name: f.read_bytes() for f in first["path"].iterdir()}
    again = run(tmp_path, [p])
    assert again["path"] == first["path"] and again["created"] is False
    assert {f.name: f.read_bytes() for f in again["path"].iterdir()} == before


def test_other_inputs_give_another_bundle_and_same_inputs_same_manifest(tmp_path):
    p = write_export(tmp_path / "fb", "a", [record(1, "câu phản hồi mới", "HATE")])
    base, with_fb, elsewhere = run(tmp_path), run(tmp_path, [p]), run(tmp_path, [p], reg="reg2")
    assert base["path"].name != with_fb["path"].name == elsewhere["path"].name
    a, b = registry.verify_bundle(with_fb["path"]), registry.verify_bundle(elsewhere["path"])
    for volatile in ("created_at", "model_sha256"):
        a.pop(volatile), b.pop(volatile)
    assert a == b
    texts = pd.Series(["câu phản hồi mới", "trời đẹp"])
    np.testing.assert_allclose(joblib.load(with_fb["path"] / registry.MODEL_FILE).predict_proba_toxic(texts),
                               joblib.load(elsewhere["path"] / registry.MODEL_FILE).predict_proba_toxic(texts))


def test_service_scorer_can_load_a_candidate(tmp_path):
    from services.moderation.scorer import TfidfScorer

    result = run(tmp_path)
    cal = load_config("calibration")
    s = TfidfScorer.load(result["path"] / registry.MODEL_FILE, result["path"] / registry.CALIBRATION_FILE,
                         "cand", PRE, tuple(cal["temperature"]["bounds"]), cal["logit_eps"])
    assert 0 <= s.score("đồ ngốc") <= 1 and s.temperature == pytest.approx(result["metrics"]["temperature"])


@pytest.mark.parametrize("victim", [registry.MODEL_FILE, registry.CALIBRATION_FILE, registry.MANIFEST_FILE])
def test_tampered_or_incomplete_bundle_fails_verification(tmp_path, victim):
    path = run(tmp_path)["path"]
    (path / victim).write_bytes((path / victim).read_bytes()[:-2])
    with pytest.raises(registry.BundleError):
        registry.verify_bundle(path)
    (path / victim).unlink()
    with pytest.raises(registry.BundleError):
        registry.verify_bundle(path)


def test_gold_added_after_export_is_still_excluded(tmp_path):
    p = write_export(tmp_path / "fb", "a", [record(1, "câu sau này vào gold", "HATE")])
    gold = tmp_path / "gold_test.csv"
    pd.DataFrame({"text": ["Câu sau này vào GOLD"]}).to_csv(gold, index=False, encoding="utf-8")
    m = run(tmp_path, [p], gold=[gold])["metrics"]
    assert m["data"]["n_feedback_added"] == 0 and m["data"]["n_feedback_dropped_eval_overlap"] == 1


def test_leaking_splits_stop_the_retrain(tmp_path):
    data = splits()
    data["train"] = pd.concat([data["train"], data["val"].head(1)], ignore_index=True)
    with pytest.raises(AssertionError, match="Rò rỉ"):
        run(tmp_path, data=data)
    assert not (tmp_path / "reg").exists()


def test_invalid_conflict_mode_rejected():
    from src.moderation.feedback import validate_feedback_config
    from src.moderation.policy import load_policy

    with pytest.raises(ValueError):
        validate_feedback_config({**FB, "on_train_conflict": "x"}, load_policy())


# --- lệnh ----------------------------------------------------------------------

def script(tmp_path, monkeypatch, *argv):
    reports = []
    monkeypatch.setattr(retrain_script, "write_report", lambda n, m, meta: reports.append((n, m, meta)) or tmp_path)
    monkeypatch.setattr(retrain_script, "build_vihos_splits", lambda: (splits(), {}))
    monkeypatch.setattr(retrain_script, "gold_files", lambda: [])
    monkeypatch.setattr(retrain_script, "load_tfidf_cfg", tiny_cfg)
    code = retrain_script.main(["--registry", str(tmp_path / "reg"), "--feedback-dir", str(tmp_path / "fb"), *argv])
    return code, reports


def test_script_picks_real_exports_only_and_reports_on_val(tmp_path, monkeypatch):
    write_export(tmp_path / "fb", "feedback-a", [record(1, "câu thật mới", "HATE")])
    write_export(tmp_path / "fb", "feedback-demo-b", [record(2, "câu demo mới", "HATE")], demo=True)
    code, [(name, metrics, meta)] = script(tmp_path, monkeypatch)
    assert code == 0 and name.startswith("retrain_tfidf-")
    assert metrics["data"]["n_feedback_added"] == 1 and [s["file"] for s in metrics["feedback_files"]] == ["feedback-a.jsonl"]
    assert meta["split"] == "val" and meta["synthetic"] is False


def test_script_demo_mode_is_synthetic(tmp_path, monkeypatch):
    write_export(tmp_path / "fb", "feedback-demo-b", [record(2, "câu demo mới", "HATE")], demo=True)
    code, [(_, metrics, meta)] = script(tmp_path, monkeypatch, "--demo")
    assert code == 0 and meta["synthetic"] is True and metrics["data"]["n_feedback_added"] == 1


def test_script_reports_bad_export_without_creating_anything(tmp_path, monkeypatch):
    p = write_export(tmp_path / "fb", "feedback-a", [record(1, "câu mới", "HATE")])
    p.write_bytes(b"{}\n")
    code, reports = script(tmp_path, monkeypatch)
    assert code == 1 and not reports and not (tmp_path / "reg").exists()


def test_registry_is_git_ignored_and_task_exists():
    assert FB["registry_dir"].startswith("models/")
    assert "models/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert '"retrain"' in (ROOT / "tasks.py").read_text(encoding="utf-8")
