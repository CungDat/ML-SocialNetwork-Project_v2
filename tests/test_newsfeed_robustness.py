"""Slice 5.3: bootstrap theo phiên, ablation theo nhóm feature, nhiều seed. Dữ liệu ở đây là MÔ PHỎNG."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import tasks
from src.common.config import load_config
from src.newsfeed.features import FEATURES
from src.newsfeed.robustness import (
    aggregate, paired_bootstrap, render_robustness, run_seed, validate_robustness_config,
)
from tests.test_newsfeed_eval import approved, prepared, sandbox  # noqa: F401 (fixture dùng chung)

pytest.importorskip("lightgbm", reason="cần requirements-newsfeed.txt")
from scripts import eval_newsfeed  # noqa: E402
from src.newsfeed.oracle import oracle_scores  # noqa: E402
from src.newsfeed.ranker import train_ranker  # noqa: E402
from src.newsfeed.simulate import simulate  # noqa: E402

CFG = load_config("newsfeed")


def small():
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8)
    cfg["features"].update(warmup_days=3, val_days=2, test_days=2)
    cfg["ranker"].update(grid={"num_leaves": [7], "learning_rate": [0.1]}, max_rounds=30, early_stopping_rounds=5)
    cfg["robustness"].update(seeds=[42, 43], bootstrap_samples=200, ablation_groups={
        "topic": ["viewer_topic_share", "viewer_topic_ctr"],
        "rest": [f for f in FEATURES if f not in ("viewer_topic_share", "viewer_topic_ctr")],
    })
    return cfg


# --- cấu hình ------------------------------------------------------------------

def test_shipped_ablation_groups_partition_the_features_and_five_seeds_are_declared():
    validate_robustness_config(CFG)
    grouped = [f for g in CFG["robustness"]["ablation_groups"].values() for f in g]
    assert sorted(grouped) == sorted(FEATURES)
    assert len(CFG["robustness"]["seeds"]) == 5 and CFG["robustness"]["seeds"][0] == load_config("base")["seed"]


@pytest.mark.parametrize("patch", [
    {"seeds": [42]}, {"seeds": [42, 42]}, {"bootstrap_samples": 10}, {"confidence": 1.0},
    {"ablation_groups": {"x": ["position"]}}, {"ablation_groups": {"x": []}},
    {"ablation_groups": {"x": list(FEATURES)}},
    {"ablation_groups": {"a": ["is_friend"], "b": ["is_friend"]}},
])
def test_invalid_robustness_config(patch):
    cfg = copy.deepcopy(CFG)
    cfg["robustness"].update(patch)
    with pytest.raises(ValueError):
        validate_robustness_config(cfg)


def test_robustness_section_does_not_revoke_the_users_approval():
    from src.newsfeed.evaluate import check_approved

    check_approved(CFG, load_config("base")["seed"])


# --- bootstrap -------------------------------------------------------------------

def test_paired_bootstrap_mean_interval_and_reproducibility():
    d = np.random.default_rng(0).normal(0.1, 1.0, 2000)
    a = paired_bootstrap(d, samples=2000, confidence=0.95, seed=1)
    assert a == paired_bootstrap(d, samples=2000, confidence=0.95, seed=1)
    assert a["mean"] == pytest.approx(d.mean()) and a["low"] < d.mean() < a["high"]
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    assert a["high"] - a["low"] == pytest.approx(2 * half, rel=0.15)


def test_paired_bootstrap_of_a_constant_is_exact_and_bad_input_rejected():
    assert paired_bootstrap(np.full(50, 0.25), 200, 0.95, 1) == {"mean": 0.25, "low": 0.25, "high": 0.25}
    for bad in (np.array([]), np.array([np.nan, 1.0])):
        with pytest.raises(ValueError):
            paired_bootstrap(bad, 200, 0.95, 1)


# --- ablation + seed -----------------------------------------------------------------

def test_ranker_can_be_trained_on_a_subset_of_features():
    cfg = small()
    from src.newsfeed.features import build_features, time_split

    splits, _ = time_split(build_features(simulate(cfg, 7)["observable"], cfg), cfg)
    keep = ["is_friend", "post_age_h"]
    r = train_ranker(splits["train"], splits["val"], cfg, 7, features=keep)
    assert r.model.feature_name() == keep and len(r.predict(splits["test"])) == len(splits["test"])
    with pytest.raises(ValueError):
        train_ranker(splits["train"], splits["val"], cfg, 7, features=["position"])


@pytest.fixture(scope="module")
def runs():
    cfg = small()
    oracle = lambda world: (lambda t, c, s: oracle_scores(t, world["observable"], world["latent"], c))  # noqa: E731
    return cfg, [run_seed(cfg, s, oracle) for s in cfg["robustness"]["seeds"]]


def test_each_seed_reports_systems_difference_and_every_ablation(runs):
    cfg, results = runs
    r = results[0]
    assert r["seed"] == 42 and {"lambdamart", "oracle_reference", "heuristic", "random"} <= set(r["test"])
    assert r["best_baseline_on_val"] in ("newest", "popular", "friends_first", "heuristic")
    d = r["lambdamart_minus_best"]
    assert d["mean"] == pytest.approx(r["test"]["lambdamart"]["ndcg@10"] - r["test"][r["best_baseline_on_val"]]["ndcg@10"])
    assert d["low"] <= d["mean"] <= d["high"]
    assert set(r["ablation"]) == set(cfg["robustness"]["ablation_groups"])
    for name, a in r["ablation"].items():
        assert a["mean"] == pytest.approx(r["test"]["lambdamart"]["ndcg@10"] - a["ndcg_without"])
    assert r["test"]["lambdamart"] != results[1]["test"]["lambdamart"]


def test_aggregate_summarises_across_seeds(runs):
    cfg, results = runs
    s = aggregate(results, cfg)
    values = [r["test"]["heuristic"]["ndcg@10"] for r in results]
    assert s["systems"]["heuristic"]["ndcg@10"]["mean"] == pytest.approx(np.mean(values))
    assert s["systems"]["heuristic"]["ndcg@10"]["sd"] == pytest.approx(np.std(values, ddof=1))
    diffs = [r["lambdamart_minus_best"]["mean"] for r in results]
    assert s["lambdamart_minus_best"]["mean"] == pytest.approx(np.mean(diffs))
    assert s["lambdamart_minus_best"]["seeds_positive"] == sum(d > 0 for d in diffs)
    assert s["lambdamart_minus_best"]["seeds_ci_above_zero"] <= len(results)
    assert set(s["ablation"]) == set(cfg["robustness"]["ablation_groups"])


def test_every_robustness_table_says_simulated(runs):
    cfg, results = runs
    text = render_robustness({"summary": aggregate(results, cfg), "runs": results},
                             {"git_commit": "abc", "frozen_sha256": "f" * 64})
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert len(headings) >= 4 and all("MÔ PHỎNG" in h for h in headings)


# --- lệnh ----------------------------------------------------------------------------

def test_script_robustness_writes_labelled_reports(tmp_path, monkeypatch, sandbox):  # noqa: F811
    root, _ = sandbox
    data = prepared(tmp_path, monkeypatch, approved(small()))
    assert eval_newsfeed.main(["--data", str(data), "--robustness"]) == 0
    payload = json.loads((root / "simulated" / "newsfeed_robustness.json").read_text(encoding="utf-8"))
    assert [r["seed"] for r in payload["metrics"]["runs"]] == [42, 43] and payload["meta"]["label"] == "MÔ PHỎNG"
    assert "MÔ PHỎNG" in (root / "simulated" / "newsfeed_robustness.md").read_text(encoding="utf-8")
    assert not (root / "simulated" / "newsfeed_ranking.json").exists()


def test_script_robustness_also_needs_approval(tmp_path, monkeypatch, sandbox):  # noqa: F811
    cfg = small()
    cfg["evaluation"]["approved_sha256"] = None
    data = prepared(tmp_path, monkeypatch, cfg)
    assert eval_newsfeed.main(["--data", str(data), "--robustness"]) == 2 and not sandbox[0].exists()


def test_results_command_regenerates_newsfeed_from_clean_code_only(monkeypatch, capsys):
    import argparse

    log = []
    monkeypatch.setattr(tasks, "run", lambda *a: log.append(a) or 0)
    monkeypatch.setattr(tasks, "vihos_available", lambda: True)
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    assert tasks.cmd_results(argparse.Namespace(voz=False, allow_dirty=False)) == 0
    assert log[-len(tasks.NEWSFEED_STEPS):] == list(tasks.NEWSFEED_STEPS)
    log.clear()
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "c" * 40, "git_dirty": True})
    assert tasks.cmd_results(argparse.Namespace(voz=False, allow_dirty=True)) == 0
    assert not any("newsfeed" in part for step in log for part in step)
    assert "newsfeed" in capsys.readouterr().out
