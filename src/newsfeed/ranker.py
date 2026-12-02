"""LambdaMART (LightGBM) trên các feature point-in-time. Nhóm = phiên, nhãn = click.

Tham số chọn trên VAL theo đúng chỉ số của dự án; hàm này không nhận và không thấy test.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.newsfeed.features import FEATURES
from src.newsfeed.metrics import ranking_metrics

TUNABLE = ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")


def validate_ranker_config(cfg: dict) -> None:
    r = cfg["ranker"]
    grid = r["grid"]
    if not grid or set(grid) - set(TUNABLE) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError(f"ranker.grid cần danh sách giá trị không rỗng cho các khóa trong {TUNABLE}")
    if not r["max_rounds"] >= 1 or not r["early_stopping_rounds"] >= 1:
        raise ValueError("ranker.max_rounds và early_stopping_rounds phải >= 1")


def grid_points(cfg: dict) -> list[dict]:
    grid = cfg["ranker"]["grid"]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def _grouped(table: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Chỉ phiên có click (phiên không click không tạo cặp so sánh), gom theo phiên, TRONG phiên xáo theo seed.

    LightGBM phá hòa theo thứ tự dòng, cả khi tính gradient lẫn NDCG để dừng sớm. impression_id tăng theo vị
    trí hiển thị, nên giữ thứ tự đó sẽ đưa vị trí vào mô hình. Kết quả không phụ thuộc thứ tự dòng đầu vào.
    """
    clicked = table.groupby("session_id")["click"].transform("sum") > 0
    t = table[clicked].sort_values("impression_id", kind="mergesort")
    if not len(t):
        raise ValueError("không phiên nào có click để train/chọn mô hình")
    t = t.assign(_order=np.random.default_rng([seed, 2]).random(len(t)))
    t = t.sort_values(["session_id", "_order"], kind="mergesort").drop(columns="_order")
    return t, t.groupby("session_id", sort=False).size().to_numpy()


@dataclass
class Ranker:
    model: lgb.Booster
    features: list
    params: dict
    rounds: int
    trials: list

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return self.model.predict(table[self.features])

    def importance(self) -> dict:
        gain = self.model.feature_importance(importance_type="gain").astype(float)
        total = gain.sum() or 1.0
        return {name: float(g / total) for name, g in zip(self.model.feature_name(), gain)}


def train_ranker(train: pd.DataFrame, val: pd.DataFrame, cfg: dict, seed: int,
                 features: list | tuple = FEATURES) -> Ranker:
    validate_ranker_config(cfg)
    if not features or set(features) - set(FEATURES):
        raise ValueError("features phải là tập con không rỗng của FEATURES")
    if not train["shown_at"].max() < val["shown_at"].min():
        raise ValueError("train phải kết thúc trước khi val bắt đầu (thời gian)")
    r, k = cfg["ranker"], cfg["metrics"]["ndcg_k"]
    (tr, tr_groups), (va, va_groups) = _grouped(train, seed), _grouped(val, seed)
    columns = list(features)
    best, trials = None, []
    for point in grid_points(cfg):
        params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [k], "verbosity": -1, "seed": seed,
                  "deterministic": True, "force_row_wise": True, "num_threads": 1, "feature_pre_filter": False,
                  **point}
        train_set = lgb.Dataset(tr[columns], label=tr["click"], group=tr_groups)
        booster = lgb.train(
            params, train_set, num_boost_round=r["max_rounds"],
            valid_sets=[lgb.Dataset(va[columns], label=va["click"], group=va_groups, reference=train_set)],
            callbacks=[lgb.early_stopping(r["early_stopping_rounds"], verbose=False)])
        rounds = booster.best_iteration or r["max_rounds"]
        model = lgb.Booster(model_str=booster.model_to_string(num_iteration=rounds))
        ndcg = ranking_metrics(val, model.predict(val[columns]), k, (1,), seed)[0][f"ndcg@{k}"]
        trials.append({"params": point, "rounds": int(rounds), "val_ndcg": ndcg})
        if best is None or ndcg > best[0]:
            best = (ndcg, model, point, int(rounds))
    return Ranker(model=best[1], features=columns, params=best[2], rounds=best[3], trials=trials)
