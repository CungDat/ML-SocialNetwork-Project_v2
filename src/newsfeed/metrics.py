"""Chỉ số xếp hạng theo phiên: NDCG@k, MRR, Recall@k (nhãn nhị phân).

Mỗi phiên được xếp lại đúng những bài đã hiển thị. Phiên không có bài nào dương bị loại (chỉ số không xác định)
và được đếm. Hòa điểm được phá bằng khóa ngẫu nhiên gắn theo impression_id, nên không ưu ái thứ tự dòng.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ranking_metrics(table: pd.DataFrame, scores: np.ndarray, ndcg_k: int, recall_ks: tuple, seed: int,
                    label: str = "click") -> tuple[dict, pd.DataFrame]:
    """Trả (trung bình, bảng theo phiên chỉ số session_id)."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(table) or not np.isfinite(scores).all():
        raise ValueError("cần đúng một điểm hữu hạn cho mỗi dòng")
    d = pd.DataFrame({"session": table["session_id"].to_numpy(), "impression": table["impression_id"].to_numpy(),
                      "y": table[label].to_numpy().astype(float), "score": scores})
    d = d.sort_values("impression", kind="mergesort")
    d["tie"] = np.random.default_rng(seed).random(len(d))
    d = d.sort_values(["session", "score", "tie"], ascending=[True, False, True], kind="mergesort")
    d["rank"] = d.groupby("session").cumcount() + 1
    positives = d.groupby("session")["y"].sum()
    d = d[d["session"].isin(positives[positives > 0].index)]
    if not len(d):
        raise ValueError("không phiên nào có nhãn dương")
    n_pos = positives[positives > 0]

    discount = 1.0 / np.log2(d["rank"] + 1)
    dcg = (d["y"] * discount * (d["rank"] <= ndcg_k)).groupby(d["session"]).sum()
    ideal_table = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(1, ndcg_k + 1) + 1))])
    ideal = ideal_table[np.minimum(n_pos.to_numpy().astype(int), ndcg_k)]
    per = pd.DataFrame(index=n_pos.index)
    per["ndcg"] = dcg.to_numpy() / ideal
    per["mrr"] = 1.0 / d[d["y"] > 0].groupby("session")["rank"].min().to_numpy()
    for k in recall_ks:
        per[f"recall@{k}"] = (d["y"] * (d["rank"] <= k)).groupby(d["session"]).sum().to_numpy() / n_pos.to_numpy()
    per.index.name = "session_id"
    summary = {f"ndcg@{ndcg_k}": float(per["ndcg"].mean()), "mrr": float(per["mrr"].mean()),
               **{f"recall@{k}": float(per[f"recall@{k}"].mean()) for k in recall_ks},
               "n_sessions": int(len(per)), "n_sessions_without_click": int((positives == 0).sum())}
    return summary, per
