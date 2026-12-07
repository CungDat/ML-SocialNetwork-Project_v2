"""Xếp hạng online trên dữ liệu MÔ PHỎNG. Python thuần, không phụ thuộc HTTP.

Lịch sử được nạp đến mốc as_of (mọi thứ có thời gian < as_of) bằng đúng FeatureState mà offline dùng, nên
feature online trùng feature offline tại cùng thời điểm. Yêu cầu tại thời điểm trước mốc nạp bị từ chối.
Mô hình thiếu, lỗi hoặc trả điểm không hữu hạn -> xếp theo mới nhất, degraded=true.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, defaultdict
from typing import Callable

import numpy as np
import pandas as pd

from src.newsfeed.features import FEATURES, FeatureState

log = logging.getLogger(__name__)


class InvalidRequest(ValueError):
    """API: 422."""


class UnknownUser(LookupError):
    """API: 404."""


def validate_recommendation_config(cfg: dict, policy: dict) -> None:
    actions = set(policy["actions"])
    excluded, demoted = set(cfg["exclude_actions"]), set(cfg["demote_actions"])
    if (excluded | demoted) - actions or excluded & demoted:
        raise ValueError("exclude_actions/demote_actions phải là hành động của policy và không trùng nhau")
    if not cfg["demote_penalty"] >= 0 or not cfg["cache_ttl_s"] >= 0 or not cfg["cache_max_entries"] >= 1:
        raise ValueError("demote_penalty, cache_ttl_s phải >= 0 và cache_max_entries >= 1")
    if not 1 <= cfg["default_limit"] <= cfg["max_limit"] or not cfg["max_candidates"] >= 1:
        raise ValueError("cần 1 <= default_limit <= max_limit và max_candidates >= 1")
    div = cfg.get("diversity")
    if div is not None:
        if not isinstance(div, dict):
            raise ValueError("diversity phải là dict")
        for field in ("max_per_author", "max_per_topic"):
            val = div.get(field)
            if val is not None and (type(val) is not int or val < 1):
                raise ValueError(f"diversity.{field} phải là null hoặc số nguyên >= 1")


def apply_diversity_caps(items: list[tuple], author_of: dict, topic_of: dict,
                         max_per_author: int | None, max_per_topic: int | None,
                         limit: int) -> list[tuple]:
    """Duyệt theo thứ tự điểm; bài vượt giới hạn tác giả/chủ đề bị hoãn, bổ sung từ cuối nếu thiếu."""
    if max_per_author is None and max_per_topic is None:
        return items[:limit]
    chosen: list[tuple] = []
    deferred: list[tuple] = []
    author_counts: dict[int, int] = defaultdict(int)
    topic_counts: dict[int, int] = defaultdict(int)
    for row in items:
        post = row[2]
        author = author_of[post]
        topic = topic_of[post]
        over_author = max_per_author is not None and author_counts[author] >= max_per_author
        over_topic = max_per_topic is not None and topic_counts[topic] >= max_per_topic
        if over_author or over_topic:
            deferred.append(row)
        else:
            chosen.append(row)
            author_counts[author] += 1
            topic_counts[topic] += 1
            if len(chosen) == limit:
                return chosen
    if len(chosen) < limit:
        chosen.extend(deferred[:limit - len(chosen)])
    return chosen


class RecommendationService:
    def __init__(self, data: dict, newsfeed_cfg: dict, cfg: dict, model, as_of: int | None = None,
                 clock: Callable[[], float] = time.monotonic, actions: tuple | None = None):
        from src.moderation.policy import load_policy

        policy = load_policy()
        validate_recommendation_config(cfg, policy)
        self.cfg, self.model, self.clock = cfg, model, clock
        self.actions = tuple(policy["actions"])
        self.ablation_groups: dict[str, tuple[str, ...]] = {
            name: tuple(cols) for name, cols in newsfeed_cfg.get("robustness", {}).get("ablation_groups", {}).items()
        }
        last = int(max(data["impressions"]["shown_at"].max(), data["events"]["at"].max()))
        self.as_of = last + 1 if as_of is None else int(as_of)
        self.window_s = int(newsfeed_cfg["sim"]["max_post_age_h"] * 3600)
        self.users = set(data["users"]["user_id"].tolist()) if "users" in data else None
        self.state = FeatureState(data["posts"], data["friendships"], newsfeed_cfg)
        self.seen: dict[int, set] = defaultdict(set)
        past = data["impressions"][data["impressions"]["shown_at"] < self.as_of]
        for u, p in past[["user_id", "post_id"]].itertuples(index=False, name=None):
            self.state.add_impression(u, p)
            self.seen[u].add(p)
        events = data["events"][data["events"]["at"] < self.as_of]
        for kind, u, p in events[["type", "user_id", "post_id"]].itertuples(index=False, name=None):
            self.state.add_event(kind, u, p)
        posts = data["posts"].sort_values("created_at", kind="mergesort")
        self._post_ids = posts["post_id"].to_numpy()
        self._created = posts["created_at"].to_numpy()
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._last_failed = False

    def health(self) -> dict:
        degraded = self.model is None or self._last_failed
        return {"status": "ok", "model": "degraded" if degraded else "ok", "simulated": True, "as_of": self.as_of}

    def features(self, user_id: int, post_ids: list[int], now: int) -> pd.DataFrame:
        return pd.DataFrame([self.state.row(user_id, p, now) for p in post_ids], columns=list(FEATURES))

    def _generated(self, user_id: int, now: int) -> list[int]:
        lo = np.searchsorted(self._created, now - self.window_s, side="left")
        hi = np.searchsorted(self._created, now, side="left")
        seen = self.seen.get(user_id, set())
        return [int(p) for p in self._post_ids[lo:hi] if p not in seen and self.state.author_of[p] != user_id]

    def _explicit(self, candidates: list[dict], now: int) -> tuple[list[int], dict]:
        if not 1 <= len(candidates) <= self.cfg["max_candidates"]:
            raise InvalidRequest(f"candidates phải có 1..{self.cfg['max_candidates']} bài")
        ids, flags = [], {}
        for c in candidates:
            post, action = c.get("post_id"), c.get("moderation_action")
            if type(post) is not int or post not in self.state.created_of:
                raise InvalidRequest("post_id không tồn tại")
            if self.state.created_of[post] >= now:
                raise InvalidRequest(f"bài {post} chưa tồn tại tại thời điểm xếp hạng")
            if action is not None and action not in self.actions:
                raise InvalidRequest(f"moderation_action phải thuộc {list(self.actions)}")
            if post in flags:
                raise InvalidRequest(f"bài {post} bị lặp trong candidates")
            ids.append(post)
            flags[post] = action
        return ids, flags

    def _scores(self, user_id: int, ids: list[int], now: int) -> tuple[np.ndarray, bool]:
        if self.model is not None:
            try:
                scores = np.asarray(self.model.predict(self.features(user_id, ids, now)), dtype=float)
                if scores.shape == (len(ids),) and np.isfinite(scores).all():
                    self._last_failed = False
                    return scores, False
                log.warning("mô hình trả điểm không hợp lệ")
            except Exception as e:
                log.warning("mô hình lỗi: %s", type(e).__name__)
        self._last_failed = True
        return np.array([self.state.created_of[p] for p in ids], dtype=float), True

    def _facts(self, user_id: int, post_id: int, now: int) -> dict:
        author = int(self.state.author_of[post_id])
        return {
            "is_friend": bool(author in self.state.friends.get(user_id, set())),
            "post_age_h": round(float((now - self.state.created_of[post_id]) / 3600), 4),
            "topic": int(self.state.topic_of[post_id]),
            "author_id": author,
            "post_clicks": int(self.state._get("post_click", post_id)),
        }

    def _reasons(self, user_id: int, post_ids: list[int], now: int) -> list[list[dict]]:
        if not post_ids or self.model is None or not self.ablation_groups or not hasattr(self.model, "predict_contrib"):
            return [[] for _ in post_ids]
        try:
            contrib = np.asarray(self.model.predict_contrib(self.features(user_id, post_ids, now)), dtype=float)
            if contrib.shape != (len(post_ids), len(FEATURES) + 1) or not np.isfinite(contrib).all():
                log.warning("mô hình trả pred_contrib không hợp lệ")
                return [[] for _ in post_ids]
        except Exception as e:
            log.warning("pred_contrib lỗi: %s", type(e).__name__)
            return [[] for _ in post_ids]
        feat_idx = {name: idx for idx, name in enumerate(FEATURES)}
        out: list[list[dict]] = []
        for row_i in range(len(post_ids)):
            grouped = [
                (group, float(sum(contrib[row_i, feat_idx[c]] for c in cols if c in feat_idx)))
                for group, cols in self.ablation_groups.items()
            ]
            grouped.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
            out.append([{"group": g, "contribution": val} for g, val in grouped[:3]])
        return out

    def rank(self, user_id: int, now: int | None = None, candidates: list[dict] | None = None,
             limit: int | None = None, explain: bool = False,
             max_per_author: int | None = None, max_per_topic: int | None = None,
             ranker: str = "model") -> dict:
        if type(user_id) is not int or (self.users is not None and user_id not in self.users):
            raise UnknownUser(user_id)
        limit = self.cfg["default_limit"] if limit is None else limit
        if type(limit) is not int or not 1 <= limit <= self.cfg["max_limit"]:
            raise InvalidRequest(f"limit phải trong 1..{self.cfg['max_limit']}")
        if type(explain) is not bool:
            raise InvalidRequest("explain phải là bool")
        if ranker not in ("model", "newest"):
            raise InvalidRequest("ranker phải là 'model' hoặc 'newest'")
        div_cfg = self.cfg.get("diversity") or {}
        if max_per_author is None:
            max_per_author = div_cfg.get("max_per_author")
        if max_per_topic is None:
            max_per_topic = div_cfg.get("max_per_topic")
        for field_name, cap in (("max_per_author", max_per_author), ("max_per_topic", max_per_topic)):
            if cap is not None and (type(cap) is not int or cap < 1):
                raise InvalidRequest(f"{field_name} phải là số nguyên >= 1 hoặc null")
        now = self.as_of if now is None else now
        if type(now) is not int or not self.as_of <= now < 2**53:
            raise InvalidRequest(f"now phải >= mốc nạp lịch sử {self.as_of}")
        key = (user_id, now, limit, explain, max_per_author, max_per_topic, ranker, None if candidates is None else
               tuple((c.get("post_id"), c.get("moderation_action")) for c in candidates))
        with self._lock:
            hit = self._cache.get(key)
            if hit and self.clock() - hit[0] <= self.cfg["cache_ttl_s"]:
                return {**hit[1], "cached": True}
        if candidates is None:
            ids, flags = self._generated(user_id, now), {}
        else:
            ids, flags = self._explicit(candidates, now)
        kept = [p for p in ids if flags.get(p) not in self.cfg["exclude_actions"]]
        items, degraded = [], (self.model is None and ranker == "model")
        if kept:
            if ranker == "newest":
                scores = np.array([self.state.created_of[p] for p in kept], dtype=float)
                degraded = False
            else:
                scores, degraded = self._scores(user_id, kept, now)
            time_based = degraded or ranker == "newest"
            for post, score in zip(kept, scores):
                demoted = flags.get(post) in self.cfg["demote_actions"]
                value = float(score)
                if demoted and not time_based:
                    value -= self.cfg["demote_penalty"]
                # Khi xếp theo thời gian (fallback hoặc newest), bài bị hạ xếp sau mọi bài thường
                items.append(((demoted and time_based), -value, post, value, demoted))
            items.sort()
        selected = apply_diversity_caps(
            items, self.state.author_of, self.state.topic_of, max_per_author, max_per_topic, limit
        )
        reasons_list = (
            [[] for _ in selected] if (not explain or degraded or ranker == "newest")
            else self._reasons(user_id, [int(post) for _, _, post, _, _ in selected], now)
        )
        out_items = []
        for idx, (_, _, post, value, demoted) in enumerate(selected):
            entry = {"post_id": int(post), "score": value, "demoted": demoted}
            if explain:
                entry["reasons"] = reasons_list[idx]
                entry["facts"] = self._facts(user_id, int(post), now)
            out_items.append(entry)
        result = {
            "user_id": user_id, "degraded": degraded, "cached": False, "as_of": self.as_of, "simulated": True,
            "n_removed_by_moderation": len(ids) - len(kept),
            "items": out_items,
        }
        if not degraded:
            with self._lock:
                self._cache[key] = (self.clock(), result)
                self._cache.move_to_end(key)
                while len(self._cache) > self.cfg["cache_max_entries"]:
                    self._cache.popitem(last=False)
        return result
