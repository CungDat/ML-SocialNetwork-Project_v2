"""Slice 5.2: LambdaMART (chọn trên val) và trần tham chiếu. Dữ liệu ở đây là MÔ PHỎNG."""
import ast
import copy
import math

import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.newsfeed.features import FEATURES, build_features, time_split
from src.newsfeed.metrics import ranking_metrics
from src.newsfeed.oracle import oracle_scores
from src.newsfeed.simulate import simulate

pytest.importorskip("lightgbm", reason="cần requirements-newsfeed.txt")
from src.newsfeed.ranker import grid_points, train_ranker, validate_ranker_config  # noqa: E402

CFG = load_config("newsfeed")


def small(**ranker):
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8)
    cfg["features"].update(warmup_days=3, val_days=2, test_days=2)
    cfg["ranker"].update(grid={"num_leaves": [7, 15], "learning_rate": [0.1], "min_data_in_leaf": [50]},
                         max_rounds=60, early_stopping_rounds=10)
    cfg["ranker"].update(ranker)
    return cfg


@pytest.fixture(scope="module")
def world():
    cfg = small()
    w = simulate(cfg, 7)
    splits, _ = time_split(build_features(w["observable"], cfg), cfg)
    return cfg, w, splits


@pytest.fixture(scope="module")
def fitted(world):
    cfg, _, splits = world
    return train_ranker(splits["train"], splits["val"], cfg, seed=7)


def score(table, values, cfg):
    return ranking_metrics(table, values, cfg["metrics"]["ndcg_k"], (1,), seed=7)[0]["ndcg@10"]


# --- cấu hình ------------------------------------------------------------------

def test_grid_is_the_full_product_and_shipped_config_is_valid():
    validate_ranker_config(CFG)
    g = CFG["ranker"]["grid"]
    assert len(grid_points(CFG)) == math.prod(len(v) for v in g.values())


@pytest.mark.parametrize("patch", [{"grid": {}}, {"grid": {"num_leaves": []}}, {"max_rounds": 0},
                                   {"early_stopping_rounds": 0}, {"grid": {"objective": ["binary"]}}])
def test_invalid_ranker_config(patch):
    cfg = copy.deepcopy(CFG)
    cfg["ranker"].update(patch)
    with pytest.raises(ValueError):
        validate_ranker_config(cfg)


def test_adding_the_ranker_section_did_not_revoke_the_users_approval():
    from src.newsfeed.evaluate import check_approved

    check_approved(CFG, load_config("base")["seed"])


# --- mô hình ---------------------------------------------------------------------

def test_model_uses_exactly_the_documented_features(fitted):
    assert tuple(fitted.model.feature_name()) == FEATURES


def test_best_grid_point_is_chosen_by_validation_ndcg(world, fitted):
    cfg, _, splits = world
    assert len(fitted.trials) == len(grid_points(cfg))
    best = max(fitted.trials, key=lambda t: t["val_ndcg"])
    assert fitted.params == best["params"]
    assert score(splits["val"], fitted.predict(splits["val"]), cfg) == pytest.approx(best["val_ndcg"])


def test_same_seed_same_model_and_row_order_does_not_matter(world, fitted):
    cfg, _, splits = world
    shuffled = {k: v.sample(frac=1, random_state=2) for k, v in splits.items()}
    again = train_ranker(shuffled["train"], shuffled["val"], cfg, seed=7)
    np.testing.assert_array_equal(fitted.predict(splits["test"]), again.predict(splits["test"]))


def test_labels_and_position_never_influence_predictions(world, fitted):
    _, _, splits = world
    t = splits["test"]
    other = t.assign(click=1 - t["click"], like=0, position=0)
    np.testing.assert_array_equal(fitted.predict(t), fitted.predict(other))


def test_ranker_learns_something_on_small_simulated_data(world, fitted):
    """Kiểm tra đường ống; không phải kết quả."""
    cfg, _, splits = world
    t = splits["val"]
    assert score(t, fitted.predict(t), cfg) > score(t, np.random.default_rng(0).random(len(t)), cfg) + 0.02


def test_training_needs_clicks_and_disjoint_time(world):
    cfg, _, splits = world
    with pytest.raises(ValueError):
        train_ranker(splits["train"].assign(click=0), splits["val"], cfg, seed=7)
    with pytest.raises(ValueError, match="thời gian"):
        train_ranker(splits["val"], splits["train"], cfg, seed=7)


def test_row_order_given_to_lightgbm_carries_no_display_position(world):
    """LightGBM phá hòa theo thứ tự dòng. impression_id tăng theo vị trí hiển thị, nên nếu giữ thứ tự đó thì
    một mô hình chấm mọi bài bằng nhau vẫn được NDCG của thứ tự hiển thị, làm lệch dừng sớm và gradient."""
    from src.newsfeed.ranker import _grouped

    _, _, splits = world
    t, groups = _grouped(splits["val"], seed=7)
    assert t["session_id"].is_monotonic_increasing and groups.sum() == len(t)
    rank = t.groupby("session_id", sort=False).cumcount()
    assert abs(np.corrcoef(rank, t["position"])[0, 1]) < 0.06
    first, everyone = t[rank == 0]["click"].mean(), t["click"].mean()
    assert first < everyone * 1.25
    again, _ = _grouped(splits["val"].sample(frac=1, random_state=9), seed=7)
    assert again["impression_id"].tolist() == t["impression_id"].tolist()


def test_importance_covers_every_feature(fitted):
    assert set(fitted.importance()) == set(FEATURES)


# --- trần tham chiếu ---------------------------------------------------------------

def test_oracle_follows_the_generator_formula_without_noise_or_position():
    cfg = copy.deepcopy(CFG)
    b = cfg["behaviour"]
    observable = {
        "friendships": pd.DataFrame({"user_a": [0], "user_b": [1]}),
        "posts": pd.DataFrame({"post_id": [0, 1], "author_id": [1, 2], "topic": [0, 1], "created_at": [0, 0]}),
    }
    latent = {
        "user_interest": pd.DataFrame({"user_id": [0, 0], "topic": [0, 1], "interest": [1.0, 0.25]}),
        "post_quality": pd.DataFrame({"post_id": [0, 1], "quality": [0.5, -1.0]}),
        "tie_strength": pd.DataFrame({"user_a": [0], "user_b": [1], "tie": [0.8]}),
    }
    table = pd.DataFrame({"user_id": [0, 0], "post_id": [0, 1], "shown_at": [3600 * 12, 3600 * 12],
                          "position": [9, 0]})
    fresh = 0.5 ** (12 / b["fresh_halflife_h"])
    want = [b["bias"] + b["w_interest"] * 1.0 + b["w_quality"] * 0.5 + b["w_tie"] * 0.8 + b["w_friend"]
            + b["w_fresh"] * fresh,
            b["bias"] + b["w_interest"] * 0.25 + b["w_quality"] * -1.0 + b["w_fresh"] * fresh]
    np.testing.assert_allclose(oracle_scores(table, observable, latent, cfg), want)


def test_oracle_is_a_ceiling_over_the_learned_model_on_small_data(world, fitted):
    cfg, w, splits = world
    t = pd.concat([splits["val"], splits["test"]])
    assert score(t, oracle_scores(t, w["observable"], w["latent"], cfg), cfg) > score(t, fitted.predict(t), cfg)


def imports_of(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names |= {f"{node.module}.{a.name}" for a in node.names} | {node.module}
        elif isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
    return names


def test_only_the_evaluation_script_may_import_the_oracle():
    users = []
    for folder in ("src", "scripts", "services"):
        for path in (ROOT / folder).rglob("*.py"):
            if any(n and n.startswith("src.newsfeed.oracle") for n in imports_of(path)):
                users.append(path.relative_to(ROOT).as_posix())
    assert sorted(users) == ["scripts/eval_newsfeed.py", "scripts/eval_newsfeed_serving.py"]
