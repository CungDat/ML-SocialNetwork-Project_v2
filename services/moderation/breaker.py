"""Circuit breaker cho scorer: N lỗi liên tiếp -> mở trong open_s giây -> cho đúng một lệnh thử (half-open)."""
from __future__ import annotations

import threading
import time
from typing import Callable


class CircuitBreaker:
    def __init__(self, failure_threshold: int, open_s: float, clock: Callable[[], float] = time.monotonic):
        self.failure_threshold, self.open_s, self.clock = failure_threshold, open_s, clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            return "half_open" if self._probing else "open"

    def allow(self) -> bool:
        """True thì người gọi phải kết thúc bằng success(), failure() hoặc cancel()."""
        with self._lock:
            if self._opened_at is None:
                return True
            if self._probing or self.clock() - self._opened_at < self.open_s:
                return False
            self._probing = True
            return True

    def success(self) -> None:
        with self._lock:
            self._failures, self._opened_at, self._probing = 0, None, False

    def failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._probing or self._failures >= self.failure_threshold:
                self._opened_at, self._probing = self.clock(), False

    def cancel(self) -> None:
        """Được phép gọi nhưng rốt cuộc không gọi scorer."""
        with self._lock:
            self._probing = False
