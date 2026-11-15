"""Đảm bảo print tiếng Việt không làm sập script trên console Windows (cp1252)."""
from __future__ import annotations

import sys


def setup_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
