"""Bộ test review (thử phá). Mặc định KHÔNG được thu thập để `pytest -q` thường vẫn xanh.

Chạy: RUN_REVIEW_TESTS=1 python -m pytest tests/_review -q -p no:cacheprovider
Mỗi test khẳng định hành vi MONG MUỐN; test đỏ = phát hiện lỗi/lỗ hổng của code hiện tại.
"""
import os

collect_ignore_glob = [] if os.environ.get("RUN_REVIEW_TESTS") == "1" else ["test_*.py"]
