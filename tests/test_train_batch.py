"""Chọn đợt câu cần gán để TRAIN (giàu câu nghi độc hại). Dữ liệu giả."""
import numpy as np
import pandas as pd

from scripts.make_train_batch import select_batch


def pool(n=100):
    return pd.DataFrame({"id": [f"i{i}" for i in range(n)], "text": [f"câu {i}" for i in range(n)]})


def test_takes_highest_scores_plus_random_without_overlap_and_hides_scores():
    p = np.linspace(0, 1, 100)
    batch = select_batch(pool(), p, n_high=10, n_random=15, seed=1)
    assert len(batch) == 25 and batch["id"].is_unique
    assert {f"i{i}" for i in range(90, 100)} <= set(batch["id"])
    assert list(batch.columns) == ["id", "text"]  # không lộ điểm cho người gán


def test_is_seeded_and_shuffled():
    p = np.linspace(0, 1, 100)
    a = select_batch(pool(), p, 10, 10, seed=1)
    assert a.equals(select_batch(pool(), p, 10, 10, seed=1))
    assert a["id"].tolist() != sorted(a["id"].tolist(), key=lambda s: int(s[1:]), reverse=True)


def test_small_pool_gives_everything_once():
    batch = select_batch(pool(5), np.zeros(5), 10, 10, seed=1)
    assert sorted(batch["id"]) == [f"i{i}" for i in range(5)]
