"""ModerationService: scorer + rule + decision engine + store. Python thuần, không phụ thuộc HTTP.

Bình thường dùng đúng DecisionEngine. Service chỉ thêm: idempotency, trần hành động khi ngưỡng chưa chọn
trên gold, và fallback rule-only khi không có P(độc hại) đáng tin (mục 6 của spec Sprint 3).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import concurrent.futures.thread as _futures_thread
import hashlib
import json
import logging
import math
import numbers
import random
import threading

from src.moderation.decision import DecisionEngine
from src.moderation.ops import proactive_summary
from src.moderation.rules import RuleSet, top_label
from services.moderation import metrics
from services.moderation.breaker import CircuitBreaker
from services.moderation.store import Store

log = logging.getLogger(__name__)


class InvalidContent(ValueError):
    """Đầu vào không hợp lệ (API: 422)."""


class IdempotencyConflict(RuntimeError):
    """Cùng content_id + content_version nhưng khác văn bản (API: 409)."""


class CaseNotFound(LookupError):
    """Không có case (API: 404)."""


def validate_service_config(cfg: dict, policy: dict) -> None:
    actions = policy["actions"]
    rank = {a: i for i, a in enumerate(actions)}

    def known(name: str, action: object) -> str:
        if action not in rank:
            raise ValueError(f"{name}: hành động {action!r} không có trong policy")
        return action

    queue = [known("queue_actions", a) for a in cfg["queue_actions"]]
    cap = cfg["placeholder_cap"]
    if rank[known("placeholder_cap.to", cap["to"])] >= rank[known("placeholder_cap.from", cap["from"])]:
        raise ValueError("placeholder_cap.to phải nhẹ hơn placeholder_cap.from")
    if cap["from"] != "REMOVE":
        raise ValueError("placeholder_cap.from phải là REMOVE (không tự gỡ khi ngưỡng chưa chọn)")
    if not isinstance(cap.get("allow_auto_remove"), bool):
        raise ValueError("placeholder_cap.allow_auto_remove phải là true/false")
    fb = cfg["fallback"]
    neutral = policy.get("neutral_label", "CLEAN")
    toxic = [lab for lab in policy["labels"] if lab != neutral]
    if set(fb["by_rule_label"]) != set(toxic):
        raise ValueError(f"fallback.by_rule_label cần đúng các nhãn {toxic}")
    entries = [*fb["by_rule_label"].items(), ("no_hit", fb["no_hit"])]
    for name, entry in entries:
        a = known(f"fallback.{name}", entry["action"])
        if a == "REMOVE":
            raise ValueError(f"fallback.{name}: fallback không được REMOVE")
        if a == "REVIEW" and a not in queue:
            raise ValueError("REVIEW phải nằm trong queue_actions, nếu không nội dung bị ẩn mà không ai duyệt")
    if not isinstance(fb["rescore"], bool):
        raise ValueError("fallback.rescore phải là bool")
    s = cfg["scorer"]
    if s["kind"] not in ("tfidf", "phobert"):
        raise ValueError("scorer.kind phải là tfidf hoặc phobert")
    if not s["timeout_s"] > 0 or not s["max_inflight"] >= 1:
        raise ValueError("scorer.timeout_s phải > 0 và scorer.max_inflight phải >= 1")
    b, w = cfg["breaker"], cfg["worker"]
    if not b["failure_threshold"] >= 1 or not b["open_s"] > 0:
        raise ValueError("breaker: cần failure_threshold >= 1 và open_s > 0")
    if not w["max_attempts"] >= 1 or not w["poll_s"] > 0 or not w["defer_s"] > 0:
        raise ValueError("worker: cần max_attempts >= 1, poll_s > 0, defer_s > 0")
    if not 0 < w["backoff_base_s"] <= w["backoff_max_s"]:
        raise ValueError("worker: cần 0 < backoff_base_s <= backoff_max_s")
    if not w["lease_s"] > s["timeout_s"]:
        raise ValueError("worker.lease_s phải dài hơn scorer.timeout_s, nếu không job đang chạy bị lấy lại")
    if not isinstance(w["enabled"], bool):
        raise ValueError("worker.enabled phải là bool")
    q = cfg["queue"]
    if set(q["severity"]) != set(policy["labels"]) or not all(v > 0 for v in q["severity"].values()):
        raise ValueError(f"queue.severity cần số dương cho đúng các nhãn {policy['labels']}")
    if not 0 < q["p_floor"] <= 1 or not q["age_scale_hours"] > 0:
        raise ValueError("queue.p_floor phải trong (0, 1] và queue.age_scale_hours phải > 0")
    if not 1 <= q["default_limit"] <= q["max_limit"]:
        raise ValueError("queue: cần 1 <= default_limit <= max_limit")
    rw = q.get("report_weight")
    if isinstance(rw, bool) or not isinstance(rw, numbers.Real) or not math.isfinite(rw) or rw < 0:
        raise ValueError("queue.report_weight phải là số hữu hạn >= 0")
    rep = cfg.get("reports", {})
    if type(rep.get("reopen_threshold")) is not int or rep["reopen_threshold"] < 1:
        raise ValueError("reports.reopen_threshold phải là số nguyên >= 1")
    if type(cfg["limits"].get("max_reporter_id_chars")) is not int or cfg["limits"]["max_reporter_id_chars"] < 1:
        raise ValueError("limits.max_reporter_id_chars phải là số nguyên >= 1")
    auth = cfg.get("auth", {})
    if not isinstance(auth.get("require_tokens"), bool):
        raise ValueError("auth.require_tokens phải là bool")
    if not isinstance(auth.get("require_tokens_env"), str) or not auth["require_tokens_env"].strip():
        raise ValueError("auth.require_tokens_env phải là tên biến môi trường không rỗng")
    ret = cfg.get("retention", {})
    if not isinstance(ret.get("enabled"), bool):
        raise ValueError("retention.enabled phải là bool")
    days = ret.get("redact_after_days")
    if isinstance(days, bool) or not isinstance(days, numbers.Real) or not math.isfinite(days) or days <= 0:
        raise ValueError("retention.redact_after_days phải là số hữu hạn > 0")
    for a in cfg["review"]["actions"]:
        known("review.actions", a)


def _utf8(name: str, value: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as e:
        raise InvalidContent(f"{name} không phải chuỗi Unicode hợp lệ") from e


def _make_scorer_pool(max_workers: int) -> ThreadPoolExecutor:
    """Tạo ThreadPoolExecutor một lần; khởi tạo sẵn đủ max_workers luồng từ một luồng daemon để các luồng
    worker kế thừa daemon=True và gỡ khỏi _threads_queues để scorer treo không bao giờ chặn tiến trình tắt."""
    pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="moderation-scorer")
    barrier = threading.Barrier(max_workers)

    def warm() -> None:
        futures = [pool.submit(barrier.wait, 10.0) for _ in range(max_workers)]
        for f in futures:
            f.result(timeout=10.0)

    launcher = threading.Thread(target=warm, name="moderation-scorer-init", daemon=True)
    launcher.start()
    launcher.join(timeout=10.0)
    for t in list(getattr(pool, "_threads", ())):
        _futures_thread._threads_queues.pop(t, None)
    return pool


class ModerationService:
    def __init__(self, engine: DecisionEngine, ruleset: RuleSet, ruleset_text: str, scorer, store: Store,
                 cfg: dict):
        validate_service_config(cfg, engine.policy)
        self.engine, self.ruleset, self.scorer, self.store, self.cfg = engine, ruleset, scorer, store, cfg
        self.config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        self.ruleset_sha256 = hashlib.sha256(ruleset_text.encode("utf-8")).hexdigest()
        store.register_ruleset(self.ruleset_sha256, ruleset_text)
        self.model_version_id = None if scorer is None else store.register_model(
            scorer.model_version, scorer.model_sha256, scorer.temperature)
        max_inflight = cfg["scorer"]["max_inflight"]
        self._slots = threading.BoundedSemaphore(max_inflight)
        self._pool = _make_scorer_pool(max_inflight)
        self._last_score_failed = False
        self.breaker = CircuitBreaker(**cfg["breaker"])

    def close(self) -> None:
        """Đóng pool chấm điểm mà không chờ luồng đang treo."""
        self._pool.shutdown(wait=False, cancel_futures=True)
        for t in list(getattr(self._pool, "_threads", ())):
            _futures_thread._threads_queues.pop(t, None)

    # --- đầu vào ---------------------------------------------------------------
    def _validate(self, content_id, text, content_version, is_new_account, author_id) -> str:
        lim = self.cfg["limits"]
        if not isinstance(content_id, str) or not 0 < len(content_id) <= lim["max_content_id_chars"]:
            raise InvalidContent(f"content_id phải là chuỗi 1..{lim['max_content_id_chars']} ký tự")
        _utf8("content_id", content_id)
        if not isinstance(text, str) or not text.strip() or len(text) > lim["max_chars"]:
            raise InvalidContent(f"text phải là chuỗi không rỗng, tối đa {lim['max_chars']} ký tự")
        if type(content_version) is not int or not 1 <= content_version < 2**31:
            raise InvalidContent("content_version phải là số nguyên >= 1")
        if not isinstance(is_new_account, bool):
            raise InvalidContent("is_new_account phải là bool")
        if author_id is not None:
            self._text_field("author_id", author_id, lim["max_author_id_chars"])
        return hashlib.sha256(_utf8("text", text)).hexdigest()

    @staticmethod
    def _text_field(name: str, value: object, limit: int) -> None:
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise InvalidContent(f"{name} phải là chuỗi không rỗng, tối đa {limit} ký tự")
        _utf8(name, value)

    # --- chấm điểm -------------------------------------------------------------
    def _score(self, text: str) -> tuple[float | None, str | None]:
        """(p_toxic, None) hoặc (None, lý do). Lệnh treo vẫn giữ một chỗ cho tới khi nó kết thúc."""
        if self.scorer is None:
            return None, "scorer_unavailable"
        if not self.breaker.allow():
            return None, "breaker_open"
        if not self._slots.acquire(blocking=False):
            self.breaker.cancel()
            return None, "scorer_busy"
        p, failure = self._call_scorer(text)
        if failure:
            self.breaker.failure()
        else:
            self.breaker.success()
        return p, failure

    def _call_scorer(self, text: str) -> tuple[float | None, str | None]:
        """Người gọi đã giữ một chỗ trong _slots; luồng trong pool trả chỗ khi kết thúc."""
        def work() -> float:
            try:
                return self.scorer.score(text)
            finally:
                self._slots.release()

        try:
            future = self._pool.submit(work)
        except RuntimeError:
            self._slots.release()
            return None, "scorer_unavailable"
        try:
            p = future.result(timeout=self.cfg["scorer"]["timeout_s"])
        except FuturesTimeoutError:
            return None, "scorer_timeout"
        except Exception as e:
            log.warning("scorer lỗi: %s", type(e).__name__)  # không ghi văn bản vào log
            return None, "scorer_error"
        if isinstance(p, bool) or not isinstance(p, numbers.Real) or not math.isfinite(p) or not 0 <= p <= 1:
            return None, "scorer_invalid_output"
        return float(p), None

    # --- quyết định ------------------------------------------------------------
    def evaluate(self, text: str, is_new_account: bool) -> dict:
        """Quyết định cho một văn bản, chưa lưu."""
        p, failure = self._score(text)
        self._last_score_failed = failure is not None
        hits = self.ruleset.match(text)
        if failure is None:
            d = self.engine.decide(p, hits, is_new_account, self.scorer.model_version)
            action, label, zone = d.action, d.label, d.zone
            full = d.to_dict()
            trace = {**full["trace"], "rule_hits": full["rule_hits"], "thresholds_used": full["thresholds_used"]}
            cap = self.cfg["placeholder_cap"]
            from_gold = self.engine.thresholds["status"] == "chosen_on_gold"
            if action == cap["from"] and not (from_gold and cap["allow_auto_remove"]):
                trace.update(original_action=action,
                             override_reason="auto_remove_disabled" if from_gold else "thresholds_not_from_gold")
                action = cap["to"]
        else:
            fb = self.cfg["fallback"]
            label = top_label(hits, self.engine.policy["labels"]) or self.engine.neutral
            action = (fb["by_rule_label"][label] if hits else fb["no_hit"])["action"]
            zone = None
            trace = {
                "label_source": "rule_fallback", "fallback_reason": failure, "model_version": None,
                "config_hash": self.engine.config_hash, "rule_ids": sorted({h.rule_id for h in hits}),
                "is_new_account": is_new_account, "thresholds_used": {},
                "rule_hits": [{"rule_id": h.rule_id, "label": h.label, "matched_text": h.matched_text,
                               "view": h.view} for h in hits],
            }
        trace.update(thresholds_status=self.engine.thresholds["status"], service_config_hash=self.config_hash,
                     ruleset_sha256=self.ruleset_sha256)
        return {
            "action": action, "label": label, "zone": zone, "p_toxic": p, "degraded": failure is not None,
            "trace": trace, "ruleset_sha256": self.ruleset_sha256,
            "model_version_id": None if failure else self.model_version_id,
        }

    @staticmethod
    def _result(case: dict, replayed: bool) -> dict:
        d, rv = case["decisions"][-1], case["review"]
        overturned = bool(case["appeal"]) and case["appeal"]["status"] == "overturned"
        return {
            "case_id": case["id"], "action": d["action"], "label": d["label"], "zone": d["zone"],
            "p_toxic": d["p_toxic"], "degraded": d["degraded"], "queued": case["status"] == "open",
            "replayed": replayed, "trace": d["trace"],
            # action là quyết định máy; final_action là điều backend phải áp dụng (moderator thắng)
            "review": {"action": rv["action"], "label": rv["label"]} if rv else None,
            "final_action": "ALLOW" if overturned else (rv["action"] if rv else d["action"]),
        }

    # --- hàng đợi + review -------------------------------------------------------
    def health(self) -> dict:
        self.store.count("moderation_cases")  # DB hỏng -> StoreError
        breaker = self.breaker.state
        degraded = self.scorer is None or self._last_score_failed or breaker != "closed"
        return {"status": "ok", "model": "degraded" if degraded else "ok", "breaker": breaker,
                "model_version": None if self.scorer is None else self.scorer.model_version,
                "jobs": self.store.job_counts(),
                "thresholds_status": self.engine.thresholds["status"], "n_rules": len(self.ruleset.rules)}

    # --- strike + kháng nghị -----------------------------------------------------
    def author_standing(self, author_id: str) -> dict:
        self._text_field("author_id", author_id, self.cfg["limits"]["max_author_id_chars"])
        n, s = self.store.active_strikes(author_id), self.engine.policy["strikes"]
        status = "none"
        for name, key in (("warning", "warn_at"), ("restrict_posting", "restrict_posting_at"),
                          ("temp_ban", "temp_ban_at")):
            if n >= s[key]:
                status = name
        return {"author_id": author_id, "active_strikes": n, "status": status}

    def appeal(self, case_id: int, reason: str) -> dict:
        self._text_field("reason", reason, self.cfg["review"]["max_reason_chars"])
        appeal = self.store.add_appeal(case_id, reason)
        if appeal is None:
            raise CaseNotFound(case_id)
        return appeal

    def open_appeals(self) -> list[dict]:
        return self.store.open_appeals()

    def resolve_appeal(self, appeal_id: int, outcome: str, moderator_id: str, reason: str) -> dict:
        if outcome not in ("upheld", "overturned"):
            raise InvalidContent("outcome phải là upheld hoặc overturned")
        self._text_field("moderator_id", moderator_id, self.cfg["review"]["max_moderator_id_chars"])
        self._text_field("reason", reason, self.cfg["review"]["max_reason_chars"])
        appeal = self.store.resolve_appeal(appeal_id, outcome, moderator_id, reason)
        if appeal is None:
            raise CaseNotFound(appeal_id)
        return appeal

    # --- báo cáo người dùng, prevalence, proactive ---------------------------------
    def report_content(self, case_id: int, reason: str, reporter_id: str) -> dict:
        self._text_field("reporter_id", reporter_id, self.cfg["limits"]["max_reporter_id_chars"])
        self._text_field("reason", reason, self.cfg["review"]["max_reason_chars"])
        result = self.store.add_report(case_id, reason, reporter_id,
                                       reopen_threshold=self.cfg["reports"]["reopen_threshold"])
        if result is None:
            raise CaseNotFound(case_id)
        return result

    def sample_content(self, n: int, seed: int) -> dict:
        """Mẫu ngẫu nhiên đều trên MỌI case (không chỉ hàng đợi), để người gán nhãn ước lượng prevalence."""
        ids = self.store.all_case_ids()
        picked = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
        return {"population": len(ids), "items": self.store.case_texts(picked)}

    def ops_summary(self) -> dict:
        return proactive_summary(*self.store.proactive_counts())

    def export_labels(self, after: int, limit: int) -> dict:
        """Trang review để dựng tập phản hồi. Không kèm lý do tự do của moderator."""
        items = self.store.reviewed_cases(after, limit)
        return {"items": items, "next_after": items[-1]["review_id"] if len(items) == limit else None}

    def requeue_dead_jobs(self) -> dict:
        return {"requeued": self.store.requeue_dead_jobs()}

    def metrics_text(self) -> str:
        return metrics.render(self.store.metric_counts(), self.engine.policy["actions"],
                              self.cfg["review"]["actions"], self.scorer is not None, self.breaker.state)

    def queue(self, limit: int | None = None, offset: int = 0) -> dict:
        q = self.cfg["queue"]
        limit = q["default_limit"] if limit is None else limit
        if not 1 <= limit <= q["max_limit"] or offset < 0:
            raise InvalidContent(f"limit phải trong 1..{q['max_limit']} và offset >= 0")
        return self.store.queue_page(q, limit, offset)

    def get_case(self, case_id: int) -> dict:
        case = self.store.get_case(case_id)
        if case is None:
            raise CaseNotFound(case_id)
        return case

    def review(self, case_id: int, action: str, label: str, reason: str, moderator_id: str) -> dict:
        r = self.cfg["review"]
        if action not in r["actions"]:
            raise InvalidContent(f"action phải thuộc {r['actions']}")
        if label not in self.engine.policy["labels"]:
            raise InvalidContent(f"label phải thuộc {self.engine.policy['labels']}")
        if label == self.engine.neutral and action != "ALLOW":
            raise InvalidContent(f"nội dung {label} chỉ được ALLOW")
        self._text_field("reason", reason, r["max_reason_chars"])
        self._text_field("moderator_id", moderator_id, r["max_moderator_id_chars"])
        # Strike chỉ đến từ quyết định gỡ của con người, không từ máy
        ttl = self.engine.policy["strikes"]["expire_days"] * 86400 if action == "REMOVE" else None
        case = self.store.add_review(case_id, moderator_id, action, label, reason, strike_ttl_s=ttl)
        if case is None:
            raise CaseNotFound(case_id)
        return case

    # --- kiểm duyệt --------------------------------------------------------------
    @staticmethod
    def _same_text(case: dict, text_sha256: str) -> None:
        if case["text_sha256"] != text_sha256:
            raise IdempotencyConflict(
                f"content_id={case['content_id']!r} version={case['content_version']} đã có với văn bản khác")

    def status_for(self, decision: dict) -> str:
        return "open" if decision["action"] in self.cfg["queue_actions"] else "closed"

    def _wants_rescore(self, decision: dict) -> bool:
        return decision["degraded"] and self.cfg["fallback"]["rescore"]

    def complete(self, case: dict) -> tuple[dict, bool]:
        """Quyết định cho case đang pending (worker, hoặc /moderate đến trước worker)."""
        decision = self.evaluate(case["text"], case["is_new_account"])
        return self.store.complete_case(case["id"], decision, self.status_for(decision),
                                        self._wants_rescore(decision))

    def moderate(self, content_id: str, text: str, content_version: int = 1,
                 is_new_account: bool = False, author_id: str | None = None) -> dict:
        sha = self._validate(content_id, text, content_version, is_new_account, author_id)
        case = self.store.find_case(content_id, content_version)
        if case is None:
            decision = self.evaluate(text, is_new_account)
            case, created = self.store.insert_case(
                content_id, content_version, text, sha, is_new_account, self.status_for(decision), decision,
                rescore=self._wants_rescore(decision), author_id=author_id)
            if created:
                return self._result(case, replayed=False)
        self._same_text(case, sha)
        if case["status"] == "pending":
            case, applied = self.complete(case)
            return self._result(case, replayed=not applied)
        return self._result(case, replayed=True)

    def enqueue(self, content_id: str, text: str, content_version: int = 1,
                is_new_account: bool = False, author_id: str | None = None) -> dict:
        """Nhận bất đồng bộ: lưu case + job rồi trả ngay. Gửi lại cùng khóa để xem trạng thái."""
        sha = self._validate(content_id, text, content_version, is_new_account, author_id)
        case, created = self.store.insert_case(content_id, content_version, text, sha, is_new_account,
                                               author_id=author_id)
        self._same_text(case, sha)
        final = self._result(case, replayed=True)["final_action"] if case["decisions"] else None
        return {"case_id": case["id"], "status": case["status"], "replayed": not created, "final_action": final}
