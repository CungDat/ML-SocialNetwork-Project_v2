"""Công cụ cho test vàng (Slice 1.4): tạo mẫu cần gán, độ đồng thuận giữa hai người gán, chốt nhãn, tách dev/test.

Nguyên tắc: file này KHÔNG gán nhãn. Nhãn vàng do con người quyết định; AI chỉ cung cấp phép tính và kiểm tra.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.preprocess import dedup_key, loose_key


# ------------------------------------------------------------------ kiểm tra nhãn
def check_labels(values, labels: list[str], what: str) -> list[str]:
    """Trả danh sách nhãn đã chuẩn hóa (strip, upper). Lỗi nếu thiếu hoặc không thuộc `labels`."""
    out, missing, bad = [], [], set()
    for i, v in enumerate(list(values)):
        if v is None or (isinstance(v, float) and v != v) or str(v).strip() == "":
            missing.append(i)
            continue
        s = str(v).strip().upper()
        if s not in labels:
            bad.add(str(v))
        out.append(s)
    if missing:
        raise ValueError(f"{what}: {len(missing)} dòng chưa có nhãn (dòng đầu: {missing[:5]})")
    if bad:
        raise ValueError(f"{what}: nhãn không hợp lệ {sorted(bad)}; chỉ được dùng {labels}")
    return out


# ------------------------------------------------------------------ Cohen's kappa
def cohen_kappa(a: list[str], b: list[str], labels: list[str]) -> dict:
    """Cohen's kappa cho hai người gán. kappa=None khi không xác định (cả hai chỉ dùng đúng một nhãn giống nhau)."""
    if len(a) != len(b):
        raise ValueError("Hai danh sách nhãn khác độ dài")
    n = len(a)
    if n == 0:
        raise ValueError("Không có mẫu nào")
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=float)
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    po = float(np.trace(m) / n)
    pe = float((m.sum(axis=1) * m.sum(axis=0)).sum() / (n * n))
    kappa = None if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return {"kappa": kappa, "observed_agreement": po, "expected_agreement": pe, "confusion": m.astype(int).tolist()}


def agreement_report(df: pd.DataFrame, cfg: dict) -> dict:
    c, labels = cfg["columns"], cfg["labels"]
    a = check_labels(df[c["label_a"]], labels, c["label_a"])
    b = check_labels(df[c["label_b"]], labels, c["label_b"])
    toxic = set(cfg["toxic_labels"])
    full = cohen_kappa(a, b, labels)
    binary = cohen_kappa(["toxic" if x in toxic else "clean" for x in a],
                         ["toxic" if x in toxic else "clean" for x in b], ["clean", "toxic"])
    ids = df[c["id"]].astype(str).tolist()
    disagree = [i for i, x, y in zip(ids, a, b) if x != y]
    amb = None
    if c["ambiguous_a"] in df.columns and c["ambiguous_b"] in df.columns:
        flag = lambda s: s.fillna(0).astype(str).str.strip().isin(["1", "1.0", "True", "true"])  # noqa: E731
        amb = float((flag(df[c["ambiguous_a"]]) | flag(df[c["ambiguous_b"]])).mean())
    k = full["kappa"]
    return {
        "n": len(a), "labels": labels,
        "kappa_3class": k, "kappa_binary_toxic_vs_clean": binary["kappa"],
        "observed_agreement": full["observed_agreement"], "confusion_a_rows_b_cols": full["confusion"],
        "label_counts_a": {lab: a.count(lab) for lab in labels}, "label_counts_b": {lab: b.count(lab) for lab in labels},
        "n_disagreements": len(disagree), "disagreement_ids": disagree, "ambiguous_rate": amb,
        # dung sai 1e-9: kappa đúng bằng ngưỡng không được bị loại vì sai số dấu phẩy động (0,4 -> 0,39999999999999997)
        "kappa_min": cfg["kappa_min"], "meets_kappa_min": (k is not None and k + 1e-9 >= cfg["kappa_min"]),
    }


# ------------------------------------------------------------------ chốt nhãn + tách dev/test
def finalize_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """final_label = nhãn người quyết định nếu có; nếu hai người trùng nhau thì lấy nhãn đó; còn lại là LỖI (chưa giải quyết)."""
    c, labels = cfg["columns"], cfg["labels"]
    a = check_labels(df[c["label_a"]], labels, c["label_a"])
    b = check_labels(df[c["label_b"]], labels, c["label_b"])
    given = df[c["final"]] if c["final"] in df.columns else pd.Series([None] * len(df), index=df.index)
    final, unresolved = [], []
    for i, (x, y, g) in enumerate(zip(a, b, given)):
        if g is not None and not (isinstance(g, float) and g != g) and str(g).strip() != "":
            s = str(g).strip().upper()
            if s not in labels:
                raise ValueError(f"{c['final']} dòng {i}: nhãn không hợp lệ {g!r}")
            final.append(s)
        elif x == y:
            final.append(x)
        else:
            unresolved.append(str(df[c["id"]].iloc[i]))
            final.append(None)
    if unresolved:
        raise ValueError(f"{len(unresolved)} câu bất đồng chưa có {c['final']}: {unresolved[:10]}")
    out = df.copy()
    out[c["final"]] = final
    return out


def split_gold(df: pd.DataFrame, cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách gold_dev / gold_test phân tầng theo nhãn cuối. Không trùng id, không trùng văn bản."""
    c, labels = cfg["columns"], cfg["labels"]
    d = finalize_labels(df, cfg)
    keys = d[c["text"]].map(dedup_key)
    if keys.duplicated().any():
        dup = d.loc[keys.duplicated(keep=False), c["id"]].astype(str).tolist()
        raise ValueError(f"Có văn bản trùng trong gold (sẽ gây rò rỉ dev/test): id {dup[:10]}")
    if d[c["id"]].duplicated().any():
        raise ValueError("id trùng nhau trong gold")
    counts = d[c["final"]].value_counts()
    too_few = {lab: int(counts.get(lab, 0)) for lab in labels if 0 < int(counts.get(lab, 0)) < 2}
    if too_few:
        raise ValueError(f"Mỗi nhãn cần >= 2 câu để chia dev/test; nhãn quá ít: {too_few}")
    dev, test = train_test_split(d, test_size=1.0 - cfg["dev_fraction"], stratify=d[c["final"]], random_state=seed)
    keep = [c["id"], c["text"], c["final"]]
    to_out = lambda x: x[keep].rename(columns={c["final"]: "label"}).reset_index(drop=True)  # noqa: E731
    return to_out(dev), to_out(test)


# ------------------------------------------------------------------ tạo mẫu cần gán
def text_id(text: str) -> str:
    return "g_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_template(source: pd.DataFrame, text_col: str, n: int, seed: int, forbidden_keys: set[str],
                   forbidden_loose_keys: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Lấy mẫu ngẫu nhiên (seed cố định) từ nguồn bạn có quyền dùng. Loại văn bản rỗng, trùng, và trùng với
    `forbidden_keys` (ViHOS/VOZ). Chỉ giữ cột văn bản (bỏ mọi cột khác như tên người dùng) và gán id băm từ văn bản."""
    if text_col not in source.columns:
        raise ValueError(f"Không có cột văn bản {text_col!r}; có: {list(source.columns)}")
    stats = {"n_source": int(len(source))}
    texts = source[text_col].dropna().astype(str).str.strip()
    texts = texts[texts != ""]
    stats["n_after_drop_empty"] = int(len(texts))
    keys = texts.map(dedup_key)
    keep = ~keys.duplicated() & (keys != "")
    texts, keys = texts[keep], keys[keep]
    stats["n_after_dedup"] = int(len(texts))
    bad = keys.isin(forbidden_keys)
    if forbidden_loose_keys:
        bad |= texts.map(loose_key).isin(forbidden_loose_keys)
    stats["n_dropped_overlap_with_forbidden"] = int(bad.sum())
    texts = texts[~bad]
    take = min(n, len(texts))
    stats["n_requested"], stats["n_selected"] = int(n), int(take)
    chosen = texts.sample(n=take, random_state=seed) if take else texts
    out = pd.DataFrame({"id": [text_id(t) for t in chosen], "text": chosen.tolist()})
    for col in ("label_a", "label_b", "ambiguous_a", "ambiguous_b", "final_label", "notes"):
        out[col] = ""
    return out.reset_index(drop=True), stats
