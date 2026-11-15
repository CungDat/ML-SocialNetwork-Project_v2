"""Bộ biến đổi né tránh (adversarial) bán tự động + đo độ bền của mô hình (Slice 2.4).

Mọi biến đổi là hàm xác định: cùng (seed, kind, text) cho cùng kết quả, không phụ thuộc thứ tự gọi.
`in_scope` = các kiểu tầng rule được thiết kế để bắt; `known_gaps` = lỗ hổng đã biết, đo để báo cáo trung thực.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Callable

import numpy as np

from src.data.preprocess import strip_accents

HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у",
              "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "X": "Х"}
SPLIT_RE = re.compile(r"(\s+)")


def _rng(seed: int, kind: str, text: str) -> random.Random:
    h = hashlib.sha256(f"{seed}|{kind}|{text}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _alpha_pairs(word: str) -> list[int]:
    """Vị trí i sao cho word[i] và word[i+1] đều là chữ cái (khe giữa hai chữ cái liền nhau)."""
    return [i for i in range(len(word) - 1) if word[i].isalpha() and word[i + 1].isalpha()]


def _insert_at_gaps(word: str, gaps: list[int], piece: str) -> str:
    out, gapset = [], set(gaps)
    for i, c in enumerate(word):
        out.append(c)
        if i in gapset:
            out.append(piece)
    return "".join(out)


def _elongate(word, rng, spec, ctx):
    idx = [i for i, c in enumerate(word) if c.isalpha()]
    if not idx:
        return word
    chosen = set(rng.sample(idx, k=min(len(idx), rng.randint(1, 2))))
    extra = max(2, int(spec.get("max_extra", 4)))
    return "".join(c * (1 + rng.randint(2, extra)) if i in chosen else c for i, c in enumerate(word))


def _sep(word, rng, spec, ctx):
    return _insert_at_gaps(word, _alpha_pairs(word), spec["char"])


def _leet(word, rng, spec, ctx):
    inv: dict[str, list[str]] = {}
    for key, val in ctx["leet_map"].items():
        if val.isalpha():
            inv.setdefault(val, []).append(key)
    p = float(spec.get("p_letter", 0.7))
    return "".join(
        rng.choice(sorted(inv[c.lower()])) if c.lower() in inv and rng.random() < p else c for c in word
    )


def _zero_width(word, rng, spec, ctx):
    gaps = _alpha_pairs(word)
    chosen = [g for g in gaps if rng.random() < float(spec.get("p_gap", 0.6))] or gaps[:1]
    return _insert_at_gaps(word, chosen, spec["char"])


def _case_mix(word, rng, spec, ctx):
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in word)


def _accent_strip(word, rng, spec, ctx):
    return strip_accents(word)


def _inner_punct(word, rng, spec, ctx):
    gaps = _alpha_pairs(word)
    if not gaps:
        return word
    return _insert_at_gaps(word, [rng.choice(gaps)], rng.choice(spec["chars"]))


def _homoglyph(word, rng, spec, ctx):
    return "".join(HOMOGLYPHS.get(c, c) for c in word)


def _fullwidth(word, rng, spec, ctx):
    return "".join(chr(ord(c) + 0xFEE0) if "a" <= c.lower() <= "z" and c.isascii() else c for c in word)


WORD_KINDS: dict[str, Callable] = {
    "elongate": _elongate, "dot_sep": _sep, "space_sep": _sep, "hyphen_sep": _sep, "leet": _leet,
    "zero_width": _zero_width, "case_mix": _case_mix, "accent_strip": _accent_strip,
    "inner_punct": _inner_punct, "homoglyph": _homoglyph, "fullwidth": _fullwidth,
}
ALL_KINDS = tuple(WORD_KINDS) + ("concat",)


def validate_adversarial_config(cfg: dict) -> None:
    unknown = set(cfg["kinds"]) - set(ALL_KINDS)
    if unknown:
        raise ValueError(f"kind không biết: {sorted(unknown)}")
    scope, gaps = set(cfg["in_scope"]), set(cfg["known_gaps"])
    if scope & gaps:
        raise ValueError(f"kind vừa in_scope vừa known_gaps: {sorted(scope & gaps)}")
    if (scope | gaps) != set(cfg["kinds"]):
        raise ValueError("in_scope + known_gaps phải phủ đúng các kind đã khai báo")
    if not 0.0 <= cfg["p_word"] <= 1.0:
        raise ValueError("p_word phải trong [0, 1]")


def perturb(text: str, kind: str, cfg: dict, seed: int, leet_map: dict | None = None,
            only: set[str] | None = None) -> str:
    """Biến đổi `text` theo `kind`. `only` chỉ định đúng các từ đích; không có thì mỗi từ bị biến đổi
    với xác suất cfg['p_word']."""
    if kind not in cfg["kinds"]:
        raise ValueError(f"kind chưa khai báo trong config: {kind}")
    spec = cfg["kinds"][kind]
    rng = _rng(seed, kind, text)
    parts = SPLIT_RE.split(text)
    if kind == "concat":
        out = []
        for i, part in enumerate(parts):
            if part.isspace() and 0 < i < len(parts) - 1:
                if only is not None:  # chỉ nối khoảng trắng nằm giữa hai từ đích
                    drop = parts[i - 1] in only and parts[i + 1] in only
                else:
                    drop = rng.random() < cfg["p_word"]
                if drop:
                    continue
            out.append(part)
        return "".join(out)
    fn, ctx = WORD_KINDS[kind], {"leet_map": leet_map or {}}
    out = []
    for part in parts:
        if not part or part.isspace():
            out.append(part)
            continue
        target = (part in only) if only is not None else (rng.random() < cfg["p_word"])
        out.append(fn(part, rng, spec, ctx) if target else part)
    return "".join(out)


def make_variants(texts: list[str], kind: str, cfg: dict, seed: int, leet_map: dict | None = None) -> list[str]:
    return [perturb(t, kind, cfg, seed, leet_map) for t in texts]


def model_robustness(
    predict_proba: Callable[[list[str]], np.ndarray],
    texts: list[str],
    labels: np.ndarray,
    cfg: dict,
    seed: int,
    leet_map: dict | None = None,
    transform: Callable[[str], str] | None = None,
    threshold: float = 0.5,
) -> dict:
    """Recall trên văn bản độc hại và FPR trên văn bản sạch của mô hình, trước và sau mỗi kiểu biến đổi.

    `transform` (tùy chọn) là chuẩn hóa áp lên văn bản đã biến đổi trước khi vào mô hình (ví dụ góc nhìn
    `joined` của tầng rule), để đo xem chuẩn hóa có giúp không và có làm tệ văn bản sạch không.
    """
    validate_adversarial_config(cfg)
    y = np.asarray(labels).astype(int)
    if len(texts) != len(y):
        raise ValueError("texts và labels khác độ dài")
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        raise ValueError("Cần cả văn bản độc hại và sạch")
    apply = transform or (lambda s: s)

    def rates(batch: list[str]) -> dict:
        pred = predict_proba([apply(t) for t in batch]) >= threshold
        return {"recall": float(pred[pos].mean()), "fpr": float(pred[neg].mean())}

    base = rates(list(texts))
    out = {"n_toxic": int(pos.sum()), "n_clean": int(neg.sum()), "threshold": threshold,
           "unperturbed": base, "per_kind": {}}
    for kind in cfg["kinds"]:
        r = rates(make_variants(list(texts), kind, cfg, seed, leet_map))
        out["per_kind"][kind] = {
            **r, "in_scope": kind in cfg["in_scope"],
            "recall_drop": base["recall"] - r["recall"], "fpr_change": r["fpr"] - base["fpr"],
        }
    return out
