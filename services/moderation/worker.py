"""Worker xử lý bảng jobs: 'moderate' (nội dung gửi qua /events) và 'rescore' (quyết định fallback).

Mỗi job được thuê (lease) trong lease_s giây; worker chết giữa chừng thì job được lấy lại. Lỗi -> thử lại với
backoff tăng gấp đôi; quá max_attempts -> dead. Không gọi được mô hình (không có, breaker mở, đầy chỗ) thì
hoãn mà không tính lần thử. Mọi hiệu ứng đều có điều kiện trên trạng thái case nên chạy trùng không hại.
last_error chỉ chứa mã lỗi, không chứa văn bản.
"""
from __future__ import annotations

import logging
import threading

from services.moderation.service import ModerationService
from services.moderation.store import StoreError

log = logging.getLogger(__name__)
NOT_ATTEMPTED = ("scorer_unavailable", "breaker_open", "scorer_busy")


class Worker:
    def __init__(self, service: ModerationService):
        self.service, self.store, self.cfg = service, service.store, service.cfg["worker"]
        self.poll_s = self.cfg["poll_s"]

    def run_once(self) -> bool:
        """Xử lý tối đa một job. False nếu không có job tới hạn."""
        job = self.store.claim_job(self.cfg["lease_s"], self.cfg["max_attempts"])
        if job is None:
            return False
        try:
            self._process(job)
        except StoreError:
            raise  # DB lỗi: để lease tự hết hạn
        except Exception as e:
            log.warning("job %s lỗi: %s", job["id"], type(e).__name__)
            self._fail(job, type(e).__name__)
        return True

    def _process(self, job: dict) -> None:
        case = self.store.get_case(job["case_id"])
        if job["kind"] == "moderate":
            if case["status"] == "pending":
                self.service.complete(case)
            self.store.finish_job(job)
            return
        if case["review"] or not case["decisions"] or not case["decisions"][-1]["degraded"]:
            self.store.finish_job(job)
            return
        decision = self.service.evaluate(case["text"], case["is_new_account"])
        if not decision["degraded"]:
            self.store.apply_rescore(job, decision, self.service.status_for(decision))
            return
        reason = decision["trace"]["fallback_reason"]
        if reason in NOT_ATTEMPTED:
            self.store.defer_job(job, self.store.clock() + self.cfg["defer_s"], reason)
        else:
            self._fail(job, reason)

    def _fail(self, job: dict, error: str) -> None:
        delay = min(self.cfg["backoff_base_s"] * 2 ** (job["attempts"] - 1), self.cfg["backoff_max_s"])
        self.store.retry_job(job, error, next_attempt_at=self.store.clock() + delay,
                             dead=job["attempts"] >= self.cfg["max_attempts"])

    def run_forever(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                busy = self.run_once()
            except Exception as e:  # worker không được chết lặng lẽ
                log.error("worker: %s", type(e).__name__)
                busy = False
            if not busy:
                stop.wait(self.poll_s)
