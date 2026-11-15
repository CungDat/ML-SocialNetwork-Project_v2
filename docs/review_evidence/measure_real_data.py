"""Đo đạc cho review (KHÔNG phải test, KHÔNG ghi vào results/). In ra stdout.

Chạy: PYTHONIOENCODING=utf-8 python tests/_review/measure_real_data.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.data.load_vihos import build_vihos_splits, load_vihos_raw  # noqa: E402
from src.data.preprocess import clean_dataframe, dedup_key, normalize_text  # noqa: E402
from src.data.split import make_splits  # noqa: E402


def section(t: str) -> None:
    print(f"\n=== {t} ===")


# 1. NaN / rỗng trong ViHOS thô -------------------------------------------------
section("1. ViHOS thô: ô văn bản rỗng/NaN")
cfg = load_config("data")
v = cfg["vihos"]
for rel in v["files"]:
    raw = pd.read_csv(ROOT / v["root"] / rel, encoding="utf-8")
    print(rel, "rows", len(raw), "NaN content", int(raw[v["text_column"]].isna().sum()))

# 2. dedup_key (bỏ dấu) vs khóa chính xác ---------------------------------------
section("2. dedup_key bỏ dấu vs khóa chính xác (lowercase + NFC)")
data = load_vihos_raw(cfg)
pp = cfg["preprocess"]
data["norm"] = data["text"].map(lambda t: normalize_text(t, pp))
data["exact"] = data["norm"].str.lower()
data["key"] = data["text"].map(lambda t: dedup_key(t, pp))
print("rows", len(data))
print("distinct exact:", data["exact"].nunique(), "| distinct dedup_key:", data["key"].nunique())
gk = data.groupby("key")["exact"].nunique()
print("dedup_key groups chứa >1 câu khác nhau (gộp nhầm do bỏ dấu/dấu câu/lặp ký tự):",
      int((gk > 1).sum()))
ge = data.groupby("exact")["label"].nunique()
print("nhóm exact có nhãn mâu thuẫn:", int((ge > 1).sum()))
gl = data.groupby("key")["label"].nunique()
conf_keys = set(gl[gl > 1].index)
conf_rows = int(data["key"].isin(conf_keys).sum())
print("nhóm dedup_key có nhãn mâu thuẫn:", len(conf_keys), "-> số dòng bị loại cả nhóm:", conf_rows)
only_key = [k for k in conf_keys if data.loc[data["key"] == k, "exact"].nunique() > 1]
print("  trong đó mâu thuẫn chỉ xuất hiện NHỜ bỏ dấu/dấu câu (exact khác nhau):", len(only_key))
for k in only_key[:5]:
    sub = data[data["key"] == k][["text", "label"]]
    print("   ", [(t[:50], int(l)) for t, l in sub.itertuples(index=False)])

# 2b. chồng lấn giữa các file gốc của ViHOS ------------------------------------
section("2b. ViHOS gốc: chồng lấn dedup_key giữa train/dev/test gốc")
parts = {}
for name, rel in zip(["train", "dev", "test"], v["files"]):
    d = pd.read_csv(ROOT / v["root"] / rel, encoding="utf-8")
    parts[name] = set(d[v["text_column"]].astype(str).map(lambda t: dedup_key(t, pp)))
for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
    print(f"{a} ∩ {b}:", len(parts[a] & parts[b]))

# 3. rò rỉ gần-trùng sau make_splits --------------------------------------------
section("3. Rò rỉ gần-trùng (cosine char_wb 3-5) val/test -> train sau make_splits")
splits, stats = build_vihos_splits()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
xtr = vec.fit_transform(splits["train"]["text"])
for name in ("val", "test"):
    x = vec.transform(splits[name]["text"])
    sim = (x @ xtr.T).max(axis=1).toarray().ravel()
    n = len(sim)
    print(f"{name}: n={n}  max-sim>=0.95: {np.mean(sim>=0.95):.3%}  >=0.9: {np.mean(sim>=0.9):.3%}  "
          f">=0.8: {np.mean(sim>=0.8):.3%}  >=0.7: {np.mean(sim>=0.7):.3%}  median={np.median(sim):.3f}")

# 3b. mô hình tốt hơn trên phần gần-trùng?
section("3b. Accuracy TF-IDF baseline trên test: phần gần-trùng train vs phần còn lại")
import joblib  # noqa: E402

from src.moderation.train_tfidf import TfidfLR  # noqa: E402,F401

mp = ROOT / load_config("tfidf")["output"]["model_path"]
if mp.exists():
    model = joblib.load(mp)
    te = splits["test"]
    p = model.predict_proba_toxic(te["text"])
    pred = (p >= 0.5).astype(int)
    ok = (pred == te["label"].to_numpy())
    x = vec.transform(te["text"])
    sim = (x @ xtr.T).max(axis=1).toarray().ravel()
    for thr in (0.8, 0.7):
        near = sim >= thr
        print(f"thr {thr}: near n={int(near.sum())} acc={ok[near].mean() if near.any() else float('nan'):.3f} | "
              f"far n={int((~near).sum())} acc={ok[~near].mean():.3f}")
else:
    print("không có mô hình TF-IDF đã lưu")

# 4. precision ở prevalence thực ------------------------------------------------
section("4. Precision của baseline khi prevalence thấp (tính từ results/tfidf_vihos_test.json)")
rep = json.loads((ROOT / "results/tfidf_vihos_test.json").read_text(encoding="utf-8"))
pc = rep["metrics"]["per_class"]
tpr = pc["toxic"]["recall"]
tnr = pc["clean"]["recall"]
print(f"recall(toxic)={tpr:.4f} recall(clean)={tnr:.4f}")
for prev in (0.01, 0.054, 0.10, 0.49):
    prec = tpr * prev / (tpr * prev + (1 - tnr) * (1 - prev))
    print(f"prevalence {prev:>5.1%}: precision(toxic) = {prec:.3f}")
print("meta keys trong results:", sorted(rep["meta"].keys()))

# 5. khoảng tin cậy cho test vàng 300 câu ---------------------------------------
section("5. Wilson 95% CI của recall=0.80 theo số mẫu dương trong test vàng")


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


for n in (15, 30, 60, 150):
    lo, hi = wilson(0.8, n)
    print(f"n_pos={n:>3}: [{lo:.2f}, {hi:.2f}] (độ rộng {hi-lo:.2f})")

# 6. ngưỡng tối thiểu của make_splits -------------------------------------------
section("6. make_splits 3 lớp: số mẫu tối thiểu mỗi lớp để chạy được (70/15/15)")
cfg_pre = {"preprocess": {"min_chars": 1}}
first_ok = None
for c in range(2, 30):
    rows = [{"text": f"mẫu {lab} số {i} abc", "label": lab} for lab in (0, 1, 2) for i in range(c)]
    df, _ = clean_dataframe(pd.DataFrame(rows), cfg_pre)
    try:
        make_splits(df, seed=1)
        first_ok = c
        break
    except Exception as e:  # noqa: BLE001
        last = f"{type(e).__name__}: {str(e)[:90]}"
print("lớp nhỏ nhất cần >=", first_ok, "| lỗi ở mức thấp hơn:", last)

# 7. tốc độ clean_dataframe ------------------------------------------------------
section("7. Tốc độ clean_dataframe (100k câu ~118 ký tự)")
rng = np.random.default_rng(0)
alphabet = list("abcdeghiklmnopqrstuvyáàảãạâấầẩẫậăắằẳẵặéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ ")
texts = ["".join(rng.choice(alphabet, size=118)) + f" {i}" for i in range(100_000)]
df = pd.DataFrame({"text": texts, "label": rng.integers(0, 2, 100_000)})
t0 = time.perf_counter()
out, st = clean_dataframe(df, cfg)
dt = time.perf_counter() - t0
print(f"100k dòng: {dt:.1f}s -> 200k dòng ≈ {2*dt:.0f}s ; 10.7M dòng ≈ {107*dt/60:.0f} phút")

# 8. phiên bản môi trường --------------------------------------------------------
section("8. Phiên bản môi trường")
import importlib  # noqa: E402

for m in ["numpy", "pandas", "sklearn", "scipy", "torch", "transformers", "underthesea", "pyarrow", "pytest"]:
    try:
        print(m, getattr(importlib.import_module(m), "__version__", "?"))
    except Exception:
        print(m, "MISSING")
print("python", sys.version.split()[0])
