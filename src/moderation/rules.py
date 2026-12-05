"""Tầng rule: chuẩn hóa chống né + khớp từ/cụm theo ranh giới từ + whitelist (Slice 2.1).

Chuẩn hóa (cùng một cách cho văn bản và pattern), tạo hai "góc nhìn" của văn bản:
- plain : (tùy chọn) NFKC và đổi chữ giống hệt, rồi chữ thường, NFC, bỏ zero-width/URL/mention, gộp ký tự
          lặp, đổi leetspeak (token có cả chữ và ký tự trong leet_map), dấu câu -> khoảng trắng.
- joined: như plain nhưng nối các chuỗi >=2 chữ cái đơn tách bằng ký tự phân cách ("n.g.u", "n g u" -> "ngu").
Hit từ góc nhìn joined chỉ được thêm nếu cùng (rule_id, matched_text) chưa có ở plain.
Rủi ro đã biết của joined: chuỗi chữ cái đơn hợp pháp ("a b") cũng bị nối; whitelist là lối thoát.
          Góc nhìn joined còn xóa ký tự trong inner_punct nằm giữa hai chữ ("x!yz" -> "xyz").
Chưa xử lý: viết liền không dấu cách ("concho" khi pattern là "con cho"), chữ giống hệt ngoài bảng confusables.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from src.common.config import load_config
from src.data.preprocess import normalize_text, strip_accents

MIN_PATTERN_CHARS = 2
PUNCT_RE = re.compile(r"[\W_]+")
TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    tokens: tuple[str, ...]
    accent_insensitive: bool = False
    note: str = ""


@dataclass(frozen=True)
class WhitelistEntry:
    id: str
    tokens: tuple[str, ...]
    reason: str
    blocks: frozenset[str] = field(default_factory=frozenset)  # rỗng = chặn mọi rule


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    label: str
    matched_text: str
    span: tuple[int, int]  # vị trí trong góc nhìn `view`
    view: str  # "plain" | "joined"


def _validate_norm(norm: dict) -> dict:
    run = norm.get("collapse_repeats_max_run", 1)
    if not isinstance(run, int) or isinstance(run, bool) or run < 0:
        raise ValueError("normalization.collapse_repeats_max_run phải là số nguyên >= 0")
    seps = norm.get("join_separators", [])
    if not all(isinstance(s, str) and len(s) == 1 for s in seps):
        raise ValueError("normalization.join_separators phải là danh sách ký tự đơn")
    leet = norm.get("leet_map", {})
    if not all(isinstance(k, str) and len(k) == 1 and isinstance(v, str) and len(v) == 1
               for k, v in leet.items()):
        raise ValueError("normalization.leet_map phải ánh xạ ký tự đơn -> ký tự đơn")
    strip_mentions = norm.get("strip_mentions", False)
    if not isinstance(strip_mentions, bool):
        raise ValueError("normalization.strip_mentions phải là bool")
    nfkc = norm.get("unicode_nfkc", False)
    if not isinstance(nfkc, bool):
        raise ValueError("normalization.unicode_nfkc phải là bool")
    confusables = norm.get("confusables", {})
    if not all(isinstance(k, str) and len(k) == 1 and isinstance(v, str) and len(v) == 1
               for k, v in confusables.items()):
        raise ValueError("normalization.confusables phải ánh xạ ký tự đơn -> ký tự đơn")
    inner = norm.get("inner_punct", [])
    if not all(isinstance(c, str) and len(c) == 1 and not c.isalnum() and not c.isspace() for c in inner):
        raise ValueError("normalization.inner_punct phải là danh sách ký tự dấu đơn")
    return {"collapse_repeats_max_run": run, "join_separators": list(seps), "leet_map": dict(leet),
            "strip_mentions": strip_mentions, "unicode_nfkc": nfkc, "confusables": dict(confusables),
            "inner_punct": list(inner)}


class Normalizer:
    def __init__(self, norm: dict | None = None):
        self.cfg = _validate_norm(norm or {})
        sep_chars = "".join(re.escape(s) for s in self.cfg["join_separators"])
        self._split_re = re.compile(rf"[\s{sep_chars}]+")
        self._confusables = str.maketrans({**self.cfg["confusables"],
                                           **{k.upper(): v for k, v in self.cfg["confusables"].items()}})
        inner = "".join(re.escape(c) for c in self.cfg["inner_punct"])
        self._inner_re = re.compile(rf"(?<=[^\W\d_])[{inner}]+(?=[^\W\d_])") if inner else None

    def _prep(self, text: object) -> str:
        # Mặc định KHÔNG xóa mention: "n@y"/"xyz@bc" là leetspeak, và regex mention sẽ xóa "@y"/"@bc" trước
        # khi giải mã. Đánh đổi: tên người dùng trong mention cũng được rule xét (whitelist là lối thoát).
        if isinstance(text, str):
            if self.cfg["unicode_nfkc"]:
                text = unicodedata.normalize("NFKC", text)
            text = text.translate(self._confusables)
        return normalize_text(
            text,
            {"lowercase": True, "collapse_repeats_max_run": self.cfg["collapse_repeats_max_run"],
             "strip_mentions": self.cfg["strip_mentions"]},
        )

    def _leet(self, token: str) -> str:
        leet = self.cfg["leet_map"]
        if not leet or not any(c.isalpha() for c in token) or not any(c in leet for c in token):
            return token
        return "".join(leet.get(c, c) for c in token)

    def _finish(self, tokens: list[str]) -> str:
        return PUNCT_RE.sub(" ", " ".join(self._leet(t) for t in tokens)).strip()

    def plain(self, text: object) -> str:
        return self._finish(self._prep(text).split())

    def joined(self, text: object) -> str:
        prepared = self._prep(text)
        if self._inner_re is not None:
            prepared = self._inner_re.sub("", prepared)
        tokens = [t for t in self._split_re.split(prepared) if t]
        out: list[str] = []
        run: list[str] = []

        def flush() -> None:
            if len(run) >= 2:
                out.append("".join(run))
            else:
                out.extend(run)
            run.clear()

        for tok in tokens:
            core = PUNCT_RE.sub("", tok)  # "u!" -> "u": dấu câu dính vào chữ cái đơn không làm gãy chuỗi
            if len(core) == 1 and core.isalpha():
                run.append(core)
            else:
                flush()
                out.append(tok)
        flush()
        return self._finish(out)

    def pattern_tokens(self, pattern: str) -> tuple[str, ...]:
        toks = tuple(self.plain(pattern).split())
        if not toks:
            raise ValueError(f"pattern rỗng sau chuẩn hóa: {pattern!r}")
        return toks


def _find(tokens: tuple[str, ...], view_tokens: list[tuple[str, int, int]], accent_insensitive: bool):
    """Trả danh sách (start, end) ký tự của mọi lần khớp liên tiếp theo ranh giới từ."""
    n = len(tokens)
    if accent_insensitive:
        pat = tuple(strip_accents(t) for t in tokens)
        words = [strip_accents(t) for t, _, _ in view_tokens]
    else:
        pat = tokens
        words = [t for t, _, _ in view_tokens]
    spans = []
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) == pat:
            spans.append((view_tokens[i][1], view_tokens[i + n - 1][2]))
    return spans


class RuleSet:
    def __init__(self, normalizer: Normalizer, rules: list[Rule], whitelist: list[WhitelistEntry]):
        self.normalizer, self.rules, self.whitelist = normalizer, rules, whitelist

    @classmethod
    def from_config(cls, cfg: dict, policy: dict) -> "RuleSet":
        norm = Normalizer(cfg.get("normalization"))
        neutral = policy.get("neutral_label", "CLEAN")
        allowed = [lab for lab in policy["labels"] if lab != neutral]
        rules: list[Rule] = []
        seen_ids: set[str] = set()
        seen_pairs: set[tuple[tuple[str, ...], str]] = set()
        for r in cfg.get("rules") or []:
            for k in ("id", "label", "pattern"):
                if not r.get(k):
                    raise ValueError(f"rule thiếu {k}: {r}")
            if r["id"] in seen_ids:
                raise ValueError(f"rule id trùng: {r['id']}")
            if r["label"] not in allowed:
                raise ValueError(f"rule {r['id']}: label {r['label']!r} phải thuộc {allowed}")
            acc = r.get("accent_insensitive", False)
            if not isinstance(acc, bool):
                raise ValueError(f"rule {r['id']}: accent_insensitive phải là bool")
            toks = norm.pattern_tokens(r["pattern"])
            if sum(len(t) for t in toks) < MIN_PATTERN_CHARS:
                # Pattern một chữ cái khớp mọi token đơn sinh ra khi người dùng tách chữ ("n.a.y" -> "n a y")
                raise ValueError(
                    f"rule {r['id']}: pattern quá ngắn ({r['pattern']!r}); cần >= {MIN_PATTERN_CHARS} chữ cái"
                )
            pair = (tuple(strip_accents(t) for t in toks) if acc else toks, r["label"])
            if pair in seen_pairs:
                raise ValueError(f"rule {r['id']}: trùng pattern và label với rule khác")
            seen_ids.add(r["id"])
            seen_pairs.add(pair)
            rules.append(Rule(r["id"], r["label"], toks, acc, r.get("note", "")))
        wl: list[WhitelistEntry] = []
        wl_ids: set[str] = set()
        for w in cfg.get("whitelist") or []:
            for k in ("id", "pattern", "reason"):
                if not w.get(k):
                    raise ValueError(f"whitelist thiếu {k}: {w}")
            if w["id"] in wl_ids:
                raise ValueError(f"whitelist id trùng: {w['id']}")
            blocks = frozenset(w.get("blocks") or [])
            unknown = blocks - seen_ids
            if unknown:
                raise ValueError(f"whitelist {w['id']}: blocks tham chiếu rule không có: {sorted(unknown)}")
            wl_ids.add(w["id"])
            wl.append(WhitelistEntry(w["id"], norm.pattern_tokens(w["pattern"]), w["reason"], blocks))
        return cls(norm, rules, wl)

    def _views(self, text: object) -> list[tuple[str, str]]:
        return [("plain", self.normalizer.plain(text)), ("joined", self.normalizer.joined(text))]

    def match(self, text: object) -> list[RuleHit]:
        if not self.rules:
            return []
        hits: list[RuleHit] = []
        seen: set[tuple[str, str]] = set()
        for name, view in self._views(text):
            if not view:
                continue
            vt = [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(view)]
            wl_spans = [(w, s) for w in self.whitelist for s in _find(w.tokens, vt, False)]
            new: list[RuleHit] = []
            for rule in self.rules:
                spans = _find(rule.tokens, vt, rule.accent_insensitive)
                if len(rule.tokens) >= 2:
                    # Cụm nhiều từ viết liền hoặc bị tách từng chữ ("q u ả b ó n g" -> một token "quảbóng"):
                    # ranh giới từ không còn, nên so cả token với pattern ghép liền.
                    compact = "".join(rule.tokens)
                    if rule.accent_insensitive:
                        compact = strip_accents(compact)
                    for tok, s, e in vt:
                        if (strip_accents(tok) if rule.accent_insensitive else tok) == compact:
                            spans.append((s, e))
                for start, end in spans:
                    if any((not w.blocks or rule.id in w.blocks) and s[0] < end and start < s[1]
                           for w, s in wl_spans):
                        continue
                    new.append(RuleHit(rule.id, rule.label, view[start:end], (start, end), name))
            for h in new:
                key = (h.rule_id, h.matched_text)
                if name == "plain" or key not in seen:
                    hits.append(h)
            seen.update((h.rule_id, h.matched_text) for h in new)
        return sorted(hits, key=lambda h: (h.view != "plain", h.span, h.rule_id))


def top_label(hits: list[RuleHit], labels: list[str]) -> str | None:
    """Nhãn nặng nhất trong các hit (labels sắp theo mức nghiêm trọng tăng dần); None nếu không có hit."""
    if not hits:
        return None
    return max((h.label for h in hits), key=labels.index)


def load_rules(policy: dict | None = None) -> RuleSet:
    from src.moderation.policy import load_policy

    return RuleSet.from_config(load_config("rules"), policy or load_policy())
