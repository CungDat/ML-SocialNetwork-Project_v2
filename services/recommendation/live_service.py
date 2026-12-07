"""Recommendation Service chế độ LIVE (G1, G2, G3, G5) trên dữ liệu thật của mạng xã hội.

Không đọc dữ liệu mô phỏng, không dùng mô hình mô phỏng. Dùng chung FeatureState với offline.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import defaultdict
from typing import Callable

import numpy as np
import pandas as pd

from services.recommendation.live_store import LiveFeedStore, NotFoundError
from services.recommendation.service import InvalidRequest, UnknownUser, apply_diversity_caps, validate_recommendation_config
from src.newsfeed.features import FEATURES, FeatureState

log = logging.getLogger(__name__)


def _check_id(value: str, max_len: int, field: str) -> str:
    if type(value) is not str or not value.strip() or len(value) > max_len:
        raise InvalidRequest(f"{field} phải là chuỗi không rỗng, tối đa {max_len} ký tự")
    return value


def _check_ts(value: int, field: str) -> int:
    if type(value) is not int or not 0 <= value < 2**53:
        raise InvalidRequest(f"{field} phải là số nguyên giây Unix hợp lệ")
    return value


class LiveRecommendationService:
    def __init__(self, store: LiveFeedStore, newsfeed_cfg: dict, cfg: dict,
                 model=None, model_id: str | None = None, model_error: str | None = None,
                 clock: Callable[[], float] = time.time):
        from src.moderation.policy import load_policy

        policy = load_policy()
        validate_recommendation_config(cfg, policy)
        self.store = store
        self.newsfeed_cfg = newsfeed_cfg
        self.cfg = cfg
        self.live_cfg = cfg["live"]
        self.actions = tuple(policy["actions"])
        self.model = model
        self.model_id = model_id
        self.model_error = model_error
        self.clock = clock
        self.max_id_len = int(self.live_cfg["max_id_length"])
        self.window_s = int(self.live_cfg["max_post_age_h"] * 3600)
        self.unknown_topic = str(self.live_cfg["unknown_topic"])
        self.fail_closed = bool(self.live_cfg["fail_closed_unmoderated"])
        self.max_impression_batch = int(self.live_cfg.get("max_impression_batch", 100))
        self.ablation_groups: dict[str, tuple[str, ...]] = {
            name: tuple(cols) for name, cols in newsfeed_cfg.get("robustness", {}).get("ablation_groups", {}).items()
        }
        self._lock = threading.RLock()
        self.users: set[str] = set()
        self.active_posts: dict[str, dict] = {}
        self.seen: dict[str, set[str]] = defaultdict(set)
        self.state = FeatureState(None, None, newsfeed_cfg)
        self.rebuild_from_store()

    def rebuild_from_store(self) -> None:
        """Dựng lại toàn bộ bộ đếm FeatureState và tập ứng viên từ SQLite (khi khởi động hoặc sau DELETE user)."""
        with self._lock:
            snap = self.store.load_all_for_replay()
            self.users = set(snap["users"])
            self.active_posts = {}
            self.seen = defaultdict(set)
            state = FeatureState(None, None, self.newsfeed_cfg)
            for a, b in snap["friendships"]:
                state.add_friendship(a, b)
            for p in snap["posts"]:
                pid = p["post_id"]
                state.add_post(pid, p["author_id"], p["topic"], p["created_at"])
                if not p["deleted"]:
                    self.active_posts[pid] = {
                        "author_id": p["author_id"],
                        "topic": p["topic"],
                        "created_at": int(p["created_at"]),
                        "moderation_action": p["moderation_action"],
                    }
            for imp in snap["impressions"]:
                if imp["post_id"] in state.author_of:
                    state.add_impression(imp["user_id"], imp["post_id"])
                    self.seen[imp["user_id"]].add(imp["post_id"])
            for ev in snap["events"]:
                if ev["post_id"] in state.author_of:
                    state.add_event(ev["type"], ev["user_id"], ev["post_id"])
            self.state = state

    def health(self) -> dict:
        return {
            "status": "ok",
            "mode": "live",
            "simulated": False,
            "model": "error" if self.model_error else (self.model_id or "none"),
            "model_error": self.model_error,
            "default_ranker": "model" if self.model is not None else "heuristic",
        }

    # --- G1: Ingestion APIs ----------------------------------------------------

    def upsert_user(self, user_id: str, created_at: int | None = None) -> dict:
        uid = _check_id(user_id, self.max_id_len, "user_id")
        now = int(self.clock()) if created_at is None else _check_ts(created_at, "created_at")
        with self._lock:
            row = self.store.upsert_user(uid, now)
            self.users.add(uid)
        return row

    def add_friendship(self, user_a: str, user_b: str, created_at: int | None = None) -> dict:
        a = _check_id(user_a, self.max_id_len, "user_a")
        b = _check_id(user_b, self.max_id_len, "user_b")
        if a == b:
            raise InvalidRequest("không thể tự kết bạn với chính mình")
        now = int(self.clock()) if created_at is None else _check_ts(created_at, "created_at")
        with self._lock:
            added = self.store.add_friendship(a, b, now)
            self.state.add_friendship(a, b)
        return {"user_a": min(a, b), "user_b": max(a, b), "added": added}

    def remove_friendship(self, user_a: str, user_b: str) -> dict:
        a = _check_id(user_a, self.max_id_len, "user_a")
        b = _check_id(user_b, self.max_id_len, "user_b")
        with self._lock:
            removed = self.store.remove_friendship(a, b)
            self.state.remove_friendship(a, b)
        return {"user_a": min(a, b), "user_b": max(a, b), "removed": removed}

    def create_post(self, post_id: str, author_id: str, created_at: int,
                    topic: str | None = None, moderation_action: str | None = None) -> dict:
        pid = _check_id(post_id, self.max_id_len, "post_id")
        aid = _check_id(author_id, self.max_id_len, "author_id")
        ts = _check_ts(created_at, "created_at")
        if topic is not None:
            topic_val = _check_id(topic, self.max_id_len, "topic")
        else:
            topic_val = self.unknown_topic
        if moderation_action is not None and moderation_action not in self.actions:
            raise InvalidRequest(f"moderation_action phải thuộc {list(self.actions)}")
        with self._lock:
            row, created = self.store.create_post(pid, aid, topic_val, ts, moderation_action)
            if created:
                self.state.add_post(pid, aid, topic_val, ts)
                self.active_posts[pid] = {
                    "author_id": aid,
                    "topic": topic_val,
                    "created_at": ts,
                    "moderation_action": moderation_action,
                }
        return {**row, "created": created}

    def update_post_moderation(self, post_id: str, moderation_action: str | None) -> dict:
        pid = _check_id(post_id, self.max_id_len, "post_id")
        if moderation_action is not None and moderation_action not in self.actions:
            raise InvalidRequest(f"moderation_action phải thuộc {list(self.actions)}")
        with self._lock:
            row = self.store.update_post_moderation(pid, moderation_action)
            if pid in self.active_posts:
                self.active_posts[pid]["moderation_action"] = moderation_action
        return row

    def delete_post(self, post_id: str) -> dict:
        pid = _check_id(post_id, self.max_id_len, "post_id")
        with self._lock:
            deleted = self.store.delete_post(pid)
            self.active_posts.pop(pid, None)
        return {"post_id": pid, "deleted": deleted}

    def record_impression(self, event_id: str, user_id: str, post_id: str, shown_at: int,
                          request_id: str | None = None, position: int | None = None) -> dict:
        eid = _check_id(event_id, self.max_id_len, "event_id")
        uid = _check_id(user_id, self.max_id_len, "user_id")
        pid = _check_id(post_id, self.max_id_len, "post_id")
        ts = _check_ts(shown_at, "shown_at")
        if request_id is not None:
            _check_id(request_id, self.max_id_len, "request_id")
        if position is not None and (type(position) is not int or position < 0):
            raise InvalidRequest("position phải là số nguyên >= 0")
        with self._lock:
            recorded = self.store.record_impression(eid, uid, pid, ts, request_id=request_id, position=position)
            if recorded and pid in self.state.author_of:
                self.state.add_impression(uid, pid)
                self.seen[uid].add(pid)
        return {"event_id": eid, "recorded": recorded}

    def record_impressions_batch(self, items: list[dict]) -> dict:
        if not 1 <= len(items) <= self.max_impression_batch:
            raise InvalidRequest(f"items phải có 1..{self.max_impression_batch} lượt hiển thị")
        cleaned: list[dict] = []
        for item in items:
            eid = _check_id(item["event_id"], self.max_id_len, "event_id")
            uid = _check_id(item["user_id"], self.max_id_len, "user_id")
            pid = _check_id(item["post_id"], self.max_id_len, "post_id")
            ts = _check_ts(item["shown_at"], "shown_at")
            req_id = item.get("request_id")
            if req_id is not None:
                _check_id(req_id, self.max_id_len, "request_id")
            pos = item.get("position")
            if pos is not None and (type(pos) is not int or pos < 0):
                raise InvalidRequest("position phải là số nguyên >= 0")
            cleaned.append({
                "event_id": eid, "user_id": uid, "post_id": pid,
                "shown_at": ts, "request_id": req_id, "position": pos,
            })
        with self._lock:
            flags = self.store.record_impressions_batch(cleaned)
            for item, ok in zip(cleaned, flags):
                if ok and item["post_id"] in self.state.author_of:
                    self.state.add_impression(item["user_id"], item["post_id"])
                    self.seen[item["user_id"]].add(item["post_id"])
        n_recorded = sum(1 for ok in flags if ok)
        return {"recorded": n_recorded, "duplicates": len(cleaned) - n_recorded, "total": len(cleaned)}

    def record_event(self, event_id: str, user_id: str, post_id: str, kind: str, at: int,
                     request_id: str | None = None) -> dict:
        eid = _check_id(event_id, self.max_id_len, "event_id")
        uid = _check_id(user_id, self.max_id_len, "user_id")
        pid = _check_id(post_id, self.max_id_len, "post_id")
        ts = _check_ts(at, "at")
        if kind not in ("click", "like", "comment"):
            raise InvalidRequest("type phải là click, like hoặc comment")
        if request_id is not None:
            _check_id(request_id, self.max_id_len, "request_id")
        with self._lock:
            recorded = self.store.record_event(eid, uid, pid, kind, ts, request_id=request_id)
            if recorded and pid in self.state.author_of:
                self.state.add_event(kind, uid, pid)
        return {"event_id": eid, "recorded": recorded}

    # --- G2 & G3: Ranking, honest explainability, pagination, stats ------------

    def _facts(self, user_id: str, post_id: str, now: int) -> dict:
        author = self.state.author_of[post_id]
        return {
            "is_friend": bool(author in self.state.friends.get(user_id, set())),
            "post_age_h": round(float((now - self.state.created_of[post_id]) / 3600.0), 4),
            "topic": self.state.topic_of[post_id],
            "author_id": author,
            "post_clicks": int(self.state._get("post_click", post_id)),
        }

    def _heuristic_terms(self, table: pd.DataFrame) -> tuple[np.ndarray, list[list[dict]]]:
        h = self.newsfeed_cfg["heuristic"]
        w = h["weights"]
        half = float(h["freshness_halflife_h"])
        term_arrays = {
            "freshness": float(w["freshness"]) * (0.5 ** (table["post_age_h"].to_numpy(dtype=float) / half)),
            "log_post_clicks": float(w["log_post_clicks"]) * np.log1p(table["post_clicks"].to_numpy(dtype=float)),
            "is_friend": float(w["is_friend"]) * table["is_friend"].to_numpy(dtype=float),
            "viewer_topic_share": float(w["viewer_topic_share"]) * table["viewer_topic_share"].to_numpy(dtype=float),
            "viewer_author_ctr": float(w["viewer_author_ctr"]) * table["viewer_author_ctr"].to_numpy(dtype=float),
        }
        total = np.zeros(len(table), dtype=float)
        for arr in term_arrays.values():
            total += arr
        reasons: list[list[dict]] = []
        names = list(term_arrays.keys())
        for i in range(len(table)):
            pairs = [(name, float(term_arrays[name][i])) for name in names]
            pairs.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
            reasons.append([{"group": g, "contribution": val} for g, val in pairs[:3]])
        return total, reasons

    def _model_reasons(self, table: pd.DataFrame) -> list[list[dict]]:
        if len(table) == 0 or self.model is None or not self.ablation_groups or not hasattr(self.model, "predict_contrib"):
            return [[] for _ in range(len(table))]
        try:
            contrib = np.asarray(self.model.predict_contrib(table), dtype=float)
            if contrib.shape != (len(table), len(FEATURES) + 1) or not np.isfinite(contrib).all():
                return [[] for _ in range(len(table))]
        except Exception as e:
            log.warning("live pred_contrib lỗi: %s", type(e).__name__)
            return [[] for _ in range(len(table))]
        feat_idx = {name: idx for idx, name in enumerate(FEATURES)}
        out: list[list[dict]] = []
        for i in range(len(table)):
            grouped = [
                (g, float(sum(contrib[i, feat_idx[c]] for c in cols if c in feat_idx)))
                for g, cols in self.ablation_groups.items()
            ]
            grouped.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
            out.append([{"group": g, "contribution": val} for g, val in grouped[:3]])
        return out

    def _features_df(self, user_id: str, post_ids: list[str], now: int) -> pd.DataFrame:
        return pd.DataFrame([self.state.row(user_id, p, now) for p in post_ids], columns=list(FEATURES))

    def _resolve_ranker(self, user_id: str, requested: str | None) -> str:
        if requested is not None and requested not in ("heuristic", "newest", "model"):
            raise InvalidRequest("ranker phải là 'heuristic', 'newest' hoặc 'model'")
        if requested == "model":
            if self.model is None:
                raise InvalidRequest("chưa có mô hình live nào được promote")
            return "model"
        if requested == "newest":
            return "newest"
        if requested == "heuristic":
            return "heuristic"
        # Mặc định (không gửi ranker): newest khi chưa có tương tác; có mô hình đã promote -> model, không thì heuristic
        has_history = (
            self.state._get("viewer_impression", user_id) > 0
            or self.state._get("viewer_click", user_id) > 0
        )
        if not has_history:
            return "newest"
        return "model" if self.model is not None else "heuristic"

    def rank(self, user_id: str, now: int | None = None, limit: int | None = None,
             explain: bool = False, max_per_author: int | None = None,
             max_per_topic: int | None = None, ranker: str | None = None,
             cursor: str | None = None) -> dict:
        uid = _check_id(user_id, self.max_id_len, "user_id")
        limit = self.cfg["default_limit"] if limit is None else limit
        if type(limit) is not int or not 1 <= limit <= self.cfg["max_limit"]:
            raise InvalidRequest(f"limit phải trong 1..{self.cfg['max_limit']}")
        if type(explain) is not bool:
            raise InvalidRequest("explain phải là bool")
        now_ts = int(self.clock()) if now is None else _check_ts(now, "now")

        div_cfg = self.cfg.get("diversity") or {}
        if max_per_author is None:
            max_per_author = div_cfg.get("max_per_author")
        if max_per_topic is None:
            max_per_topic = div_cfg.get("max_per_topic")
        for field_name, cap in (("max_per_author", max_per_author), ("max_per_topic", max_per_topic)):
            if cap is not None and (type(cap) is not int or cap < 1):
                raise InvalidRequest(f"{field_name} phải là số nguyên >= 1 hoặc null")

        with self._lock:
            if uid not in self.users:
                raise UnknownUser(uid)

            # Stable pagination via cursor "<request_id>:<offset>"
            if cursor is not None:
                if type(cursor) is not str or ":" not in cursor:
                    raise InvalidRequest("cursor không hợp lệ")
                req_id, _, off_s = cursor.rpartition(":")
                if not off_s.isdigit():
                    raise InvalidRequest("cursor không hợp lệ")
                offset = int(off_s)
                saved = self.store.get_feed_request(req_id)
                if saved is None or saved["user_id"] != uid:
                    raise InvalidRequest("cursor không tồn tại hoặc không thuộc người dùng này")
                # Filter out posts that were deleted or excluded since the first page,
                # keeping original indices so next_cursor always points right after the last returned item.
                exclude = set(self.cfg["exclude_actions"])
                demote = set(self.cfg["demote_actions"])
                eligible_pairs = [
                    (orig_idx, p)
                    for orig_idx, p in enumerate(saved["items"][offset:], start=offset)
                    if p in self.active_posts
                    and self.active_posts[p]["moderation_action"] not in exclude
                    and (not self.fail_closed or self.active_posts[p]["moderation_action"] is not None)
                ]
                page_pairs = eligible_pairs[:limit]
                page_posts = [p for _, p in page_pairs]
                has_more = len(eligible_pairs) > limit
                next_cursor = f"{req_id}:{page_pairs[-1][0] + 1}" if (has_more and page_pairs) else None
                out_items = []
                for pid in page_posts:
                    demoted = self.active_posts[pid]["moderation_action"] in demote
                    entry: dict = {"post_id": pid, "score": None, "demoted": demoted}
                    if explain:
                        entry["reasons"] = []
                        entry["facts"] = self._facts(uid, pid, now_ts)
                    out_items.append(entry)
                return {
                    "user_id": uid,
                    "request_id": req_id,
                    "ranker_used": saved["ranker_used"],
                    "simulated": False,
                    "degraded": False,
                    "cached": False,
                    "n_removed_by_moderation": 0,
                    "next_cursor": next_cursor,
                    "items": out_items,
                }

            ranker_used = self._resolve_ranker(uid, ranker)
            exclude = set(self.cfg["exclude_actions"])
            demote = set(self.cfg["demote_actions"])
            seen = self.seen.get(uid, set())
            min_ts = now_ts - self.window_s

            raw_candidates: list[str] = []
            kept: list[str] = []
            for pid, info in self.active_posts.items():
                if info["author_id"] == uid or pid in seen:
                    continue
                if not (min_ts <= info["created_at"] < now_ts):
                    continue
                raw_candidates.append(pid)
                action = info["moderation_action"]
                if action in exclude:
                    continue
                if self.fail_closed and action is None:
                    continue
                kept.append(pid)

            n_removed = len(raw_candidates) - len(kept)
            degraded = False
            ordered_items: list[tuple] = []
            reasons_by_post: dict[str, list[dict]] = {}

            if kept:
                if ranker_used == "newest":
                    scores = np.array([float(self.active_posts[p]["created_at"]) for p in kept], dtype=float)
                elif ranker_used == "heuristic":
                    df = self._features_df(uid, kept, now_ts)
                    scores, h_reasons = self._heuristic_terms(df)
                    if explain:
                        reasons_by_post = {p: r for p, r in zip(kept, h_reasons)}
                else:  # model
                    df = self._features_df(uid, kept, now_ts)
                    try:
                        scores = np.asarray(self.model.predict(df), dtype=float)
                        if scores.shape != (len(kept),) or not np.isfinite(scores).all():
                            raise ValueError("invalid scores")
                    except Exception as e:
                        log.warning("live model lỗi, fallback newest: %s", type(e).__name__)
                        scores = np.array([float(self.active_posts[p]["created_at"]) for p in kept], dtype=float)
                        degraded = True
                        ranker_used = "newest"

                time_based = degraded or ranker_used == "newest"
                for pid, score in zip(kept, scores):
                    demoted = self.active_posts[pid]["moderation_action"] in demote
                    val = float(score)
                    if demoted and not time_based:
                        val -= float(self.cfg["demote_penalty"])
                    ordered_items.append(((demoted and time_based), -val, pid, val, demoted))
                ordered_items.sort()

            # Apply diversity caps over the full candidate list if enabled, preserving backfill order
            full_ordered = apply_diversity_caps(
                ordered_items, self.state.author_of, self.state.topic_of,
                max_per_author, max_per_topic, len(ordered_items),
            )
            full_ids = [row[2] for row in full_ordered]
            selected = full_ordered[:limit]

            if explain and ranker_used == "model" and not degraded and selected:
                sel_ids = [row[2] for row in selected]
                m_reasons = self._model_reasons(self._features_df(uid, sel_ids, now_ts))
                reasons_by_post = {p: r for p, r in zip(sel_ids, m_reasons)}

            req_id = uuid.uuid4().hex
            self.store.record_feed_request(req_id, uid, ranker_used, now_ts, full_ids)

            out_items = []
            for _, _, pid, val, demoted in selected:
                entry = {"post_id": pid, "score": val, "demoted": demoted}
                if explain:
                    entry["reasons"] = reasons_by_post.get(pid, []) if (not degraded and ranker_used != "newest") else []
                    entry["facts"] = self._facts(uid, pid, now_ts)
                out_items.append(entry)

            next_cursor = f"{req_id}:{len(selected)}" if len(selected) < len(full_ids) else None
            return {
                "user_id": uid,
                "request_id": req_id,
                "ranker_used": ranker_used,
                "simulated": False,
                "degraded": degraded,
                "cached": False,
                "n_removed_by_moderation": n_removed,
                "next_cursor": next_cursor,
                "items": out_items,
            }

    def stats(self) -> dict:
        return self.store.stats_by_ranker()

    def delete_user(self, user_id: str) -> dict:
        uid = _check_id(user_id, self.max_id_len, "user_id")
        with self._lock:
            deleted = self.store.delete_user(uid)
            if not deleted:
                raise NotFoundError(f"không tìm thấy người dùng {uid}")
            self.rebuild_from_store()
        return {"user_id": uid, "deleted": True}
