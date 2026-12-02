"""Slice 5.1: ghi kết quả mô phỏng, chỉ số xếp hạng, baseline không học. Dữ liệu ở đây là tổng hợp."""
import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.moderation import evaluate as report_module
from src.moderation.evaluate import write_report
from src.newsfeed.baselines import SYSTEMS, validate_heuristic
from src.newsfeed.evaluate import NotApproved, check_approved, evaluate_scores, freeze_hash, render_table
from src.newsfeed.features import FEATURES, build_features, time_split
from src.newsfeed.metrics import ranking_metrics
from src.newsfeed.simulate import save, simulate
from scripts import build_newsfeed_features, eval_newsfeed

CFG = load_config("newsfeed")


# --- chỉ số: khớp tính tay -------------------------------------------------------

def frame(rows):
    return pd.DataFrame(rows, columns=["session_id", "impression_id", "click"])


def metrics(rows, scores, **kw):
    kw.setdefault("ndcg_k", 10)
    kw.setdefault("recall_ks", (1, 3))
    return ranking_metrics(frame(rows), np.asarray(scores, dtype=float), seed=1, **kw)


def test_hand_computed_example():
    rows = [(0, 0, 0), (0, 1, 1), (0, 2, 0), (0, 3, 1), (1, 4, 1), (1, 5, 0)]
    m, per = metrics(rows, [4, 3, 2, 1, 2, 1])
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert per["ndcg"].tolist() == pytest.approx([dcg / ideal, 1.0])
    assert per["mrr"].tolist() == pytest.approx([0.5, 1.0])
    assert per["recall@1"].tolist() == pytest.approx([0.0, 1.0])
    assert per["recall@3"].tolist() == pytest.approx([0.5, 1.0])
    assert m["ndcg@10"] == pytest.approx((dcg / ideal + 1) / 2) and m["mrr"] == pytest.approx(0.75)
    assert m["n_sessions"] == 2 and m["n_sessions_without_click"] == 0


def test_cutoff_applies_to_ndcg_but_not_mrr():
    rows = [(0, i, int(i == 3)) for i in range(4)]
    m, _ = metrics(rows, [4, 3, 2, 1], ndcg_k=2)
    assert m["ndcg@2"] == 0 and m["mrr"] == pytest.approx(0.25)


def test_sessions_without_a_click_are_excluded_and_counted():
    m, per = metrics([(0, 0, 0), (0, 1, 0), (1, 2, 1)], [1, 2, 3])
    assert m["n_sessions"] == 1 and m["n_sessions_without_click"] == 1 and len(per) == 1


def test_ties_are_broken_randomly_but_reproducibly_and_ignore_row_order():
    rows = [(s, s * 10 + i, int(i == 0)) for s in range(400) for i in range(5)]  # bài đúng luôn đứng đầu file
    m, per = metrics(rows, np.zeros(len(rows)))
    assert 0.35 < m["mrr"] < 0.57, "hòa điểm không được ưu ái thứ tự gốc"
    shuffled = frame(rows).sample(frac=1, random_state=5)
    again, per2 = ranking_metrics(shuffled, np.zeros(len(rows)), ndcg_k=10, recall_ks=(1, 3), seed=1)
    assert again == m and per2.equals(per)


@pytest.mark.parametrize("scores", [[1.0], [np.nan, 1.0], [np.inf, 1.0]])
def test_bad_scores_are_rejected(scores):
    with pytest.raises(ValueError):
        metrics([(0, 0, 1), (0, 1, 0)], scores)


def test_no_clicks_anywhere_is_an_error():
    with pytest.raises(ValueError):
        metrics([(0, 0, 0)], [1])


# --- baseline ------------------------------------------------------------------

def table(**cols):
    n = len(next(iter(cols.values())))
    base = {f: np.zeros(n) for f in FEATURES}
    base.update(impression_id=np.arange(n), session_id=np.zeros(n, dtype=int), click=np.zeros(n, dtype=int))
    base.update({k: np.asarray(v) for k, v in cols.items()})
    return pd.DataFrame(base)


def order(system, t, cfg=CFG):
    s = SYSTEMS[system](t, cfg, 1)
    return list(np.argsort(-np.asarray(s), kind="mergesort"))


def test_newest_popular_and_friends_first():
    t = table(post_age_h=[5.0, 1.0, 9.0], post_clicks=[2, 0, 7], is_friend=[0, 0, 1])
    assert order("newest", t) == [1, 0, 2]
    assert order("popular", t) == [2, 0, 1]
    assert order("friends_first", t) == [2, 1, 0]


def test_random_is_seeded_and_heuristic_uses_configured_weights():
    t = table(post_age_h=[1.0, 1.0], viewer_topic_share=[0.1, 0.9])
    assert np.array_equal(SYSTEMS["random"](t, CFG, 1), SYSTEMS["random"](t, CFG, 1))
    assert not np.array_equal(SYSTEMS["random"](t, CFG, 1), SYSTEMS["random"](t, CFG, 2))
    assert order("heuristic", t) == [1, 0]
    flipped = copy.deepcopy(CFG)
    flipped["heuristic"]["weights"] = {"viewer_topic_share": -1.0}
    assert order("heuristic", t, flipped) == [0, 1]


@pytest.mark.parametrize("weights", [{"position": 1.0}, {"click": 1.0}, {"quality": 1.0}, {}, {"is_friend": "x"}])
def test_heuristic_cannot_use_anything_but_declared_terms(weights):
    cfg = copy.deepcopy(CFG)
    cfg["heuristic"]["weights"] = weights
    with pytest.raises(ValueError):
        validate_heuristic(cfg)


def test_baselines_never_look_at_labels_or_position():
    t = table(post_age_h=[5.0, 1.0], post_clicks=[1, 2])
    t["position"] = [0, 1]
    other = t.assign(click=[1, 1], position=[1, 0])
    for name, system in SYSTEMS.items():
        np.testing.assert_array_equal(system(t, CFG, 3), system(other, CFG, 3), err_msg=name)


# --- đóng băng + ghi kết quả mô phỏng ----------------------------------------------

def approved(cfg=None):
    cfg = copy.deepcopy(cfg or CFG)
    cfg["evaluation"]["approved_sha256"] = freeze_hash(cfg, 42)
    return cfg


def test_nothing_runs_until_the_user_approves_the_frozen_config():
    cfg = copy.deepcopy(CFG)
    cfg["evaluation"]["approved_sha256"] = None
    with pytest.raises(NotApproved):
        check_approved(cfg, 42)
    check_approved(approved(), 42)


@pytest.mark.parametrize("section,key", [("sim", "n_users"), ("behaviour", "w_quality"),
                                         ("features", "prior_ctr"), ("metrics", "ndcg_k")])
def test_any_change_after_approval_revokes_it(section, key):
    cfg = approved()
    cfg[section][key] = cfg[section][key] * 2
    with pytest.raises(NotApproved):
        check_approved(cfg, 42)
    cfg = approved()
    cfg["heuristic"]["weights"]["is_friend"] = 99
    with pytest.raises(NotApproved):
        check_approved(cfg, 42)
    with pytest.raises(NotApproved):
        check_approved(approved(), 43)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """write_report ghi vào tmp thay vì results/ thật; git coi như sạch."""
    base = copy.deepcopy(load_config("base"))
    base["paths"].update(results=str(tmp_path / "r"), smoke_results=str(tmp_path / "r" / "smoke"),
                         simulated_results=str(tmp_path / "r" / "simulated"))
    real = report_module.load_config
    monkeypatch.setattr(report_module, "load_config", lambda n: base if n == "base" else real(n))
    state = {"git_commit": "c" * 40, "git_dirty": False}
    monkeypatch.setattr(report_module, "git_info", lambda: dict(state))
    return tmp_path / "r", state


def sim_meta(**over):
    return {"dataset": "newsfeed_sim", "split": "test", "synthetic": True, "simulated_report": True,
            "sim_seed": 42, **over}


def test_simulated_results_go_to_their_own_labelled_folder(sandbox):
    root, _ = sandbox
    path = write_report("x", {"a": 1}, sim_meta())
    assert path.parent == root / "simulated"
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    assert meta["label"] == "MÔ PHỎNG" and meta["reportable"] is False and meta["sim_seed"] == 42


def test_synthetic_results_still_go_to_smoke_unless_asked(sandbox):
    root, _ = sandbox
    meta = sim_meta()
    del meta["simulated_report"]
    assert write_report("x", {}, meta).parent == root / "smoke"


@pytest.mark.parametrize("over", [
    {"dataset": "vihos"}, {"dataset": "sample"}, {"synthetic": False}, {"sim_seed": None}, {"simulated_report": "yes"},
])
def test_only_declared_simulations_may_use_that_folder(sandbox, over):
    root, _ = sandbox
    with pytest.raises(ValueError):
        write_report("x", {}, sim_meta(**over))
    assert not (root / "simulated").exists()


@pytest.mark.parametrize("dirty", [True, None])
def test_simulated_report_needs_committed_code(sandbox, dirty):
    sandbox[1]["git_dirty"] = dirty
    with pytest.raises(ValueError, match="commit"):
        write_report("x", {}, sim_meta())


def test_comparison_table_of_real_data_never_picks_up_simulations():
    source = (ROOT / "scripts" / "compare.py").read_text(encoding="utf-8")
    assert "simulated" not in source and "rglob" not in source


def test_every_rendered_table_says_simulated():
    row = {"ndcg@10": 0.5, "mrr": 0.4, "recall@1": 0.1, "n_sessions": 3, "n_sessions_without_click": 1}
    result = {"splits": {s: {"random": row, "newest": row} for s in ("val", "test")}, "best_baseline_on_val": "newest"}
    text = render_table(result, {"sim_seed": 42, "git_commit": "abc", "frozen_sha256": "f" * 64})
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings and all("MÔ PHỎNG" in h for h in headings)
    assert sum(line.startswith("|---") for line in text.splitlines()) == 2, "mỗi split một bảng"


# --- đầu-cuối trên dữ liệu nhỏ --------------------------------------------------

def small():
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8)
    cfg["features"].update(warmup_days=3, val_days=2, test_days=2)
    cfg["ranker"].update(grid={"num_leaves": [7], "learning_rate": [0.1]}, max_rounds=30, early_stopping_rounds=5)
    return cfg


def prepared(tmp_path, monkeypatch, cfg):
    save(simulate(cfg, 42), tmp_path / "d", cfg, 42)
    monkeypatch.setattr(build_newsfeed_features, "load_cfg", lambda: cfg)
    monkeypatch.setattr(build_newsfeed_features, "write_report", lambda *a, **k: tmp_path)
    assert build_newsfeed_features.main(["--data", str(tmp_path / "d")]) == 0
    monkeypatch.setattr(eval_newsfeed, "load_cfg", lambda: cfg)
    return tmp_path / "d"


def test_script_evaluates_val_and_test_and_writes_a_labelled_table(tmp_path, monkeypatch, sandbox):
    root, _ = sandbox
    data = prepared(tmp_path, monkeypatch, approved(small()))
    assert eval_newsfeed.main(["--data", str(data)]) == 0
    payload = json.loads((root / "simulated" / "newsfeed_ranking.json").read_text(encoding="utf-8"))
    m = payload["metrics"]
    assert set(m["splits"]) == {"val", "test"}
    assert set(m["splits"]["test"]) == set(SYSTEMS) | {"lambdamart", "oracle_reference"}
    assert m["ranker"]["train_rows"] > 0 and set(m["lambdamart_minus_best_baseline"]) == {"val", "test"}
    assert (data / "models" / "ranker.txt").exists()
    assert m["best_baseline_on_val"] == max(
        (s for s in SYSTEMS if s != "random"), key=lambda s: m["splits"]["val"][s]["ndcg@10"])
    assert payload["meta"]["frozen_sha256"] and payload["meta"]["sim_seed"] == 42
    assert "MÔ PHỎNG" in (root / "simulated" / "newsfeed_comparison.md").read_text(encoding="utf-8")


def test_script_refuses_without_approval_and_writes_nothing(tmp_path, monkeypatch, sandbox, capsys):
    root, _ = sandbox
    cfg = small()
    cfg["evaluation"]["approved_sha256"] = None
    data = prepared(tmp_path, monkeypatch, cfg)
    assert eval_newsfeed.main(["--data", str(data)]) == 2
    assert not root.exists() and freeze_hash(cfg, 42) in capsys.readouterr().err


def test_script_rejects_features_built_from_another_configuration(tmp_path, monkeypatch, sandbox):
    cfg = approved(small())
    data = prepared(tmp_path, monkeypatch, cfg)
    changed = small()
    changed["features"]["prior_strength"] = 3
    monkeypatch.setattr(eval_newsfeed, "load_cfg", lambda: approved(changed))
    assert eval_newsfeed.main(["--data", str(data)]) == 1 and not sandbox[0].exists()


def test_history_beats_random_on_simulated_data():
    """Kiểm tra đường ống nối đúng chiều trên dữ liệu nhỏ; không phải kết quả."""
    cfg = small()
    splits, _ = time_split(build_features(simulate(cfg, 7)["observable"], cfg), cfg)
    out = evaluate_scores(splits["train"], cfg, seed=1)
    assert out["heuristic"]["ndcg@10"] > out["random"]["ndcg@10"]
