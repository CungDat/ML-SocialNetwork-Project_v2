"""/metrics dạng văn bản Prometheus. Chỉ có số đếm: không văn bản, không content_id, không tên moderator.

Số đếm lấy từ DB (bảng chỉ-thêm) nên còn nguyên sau khi khởi động lại. Mọi chuỗi nhãn đều xuất hiện, kể cả 0.
"""
from __future__ import annotations

CASE_STATUSES = ("pending", "closed", "open", "resolved")
JOB_STATUSES = ("pending", "processing", "done", "dead")


def render(counts: dict, actions: list[str], review_actions: list[str], model_loaded: bool,
           breaker_state: str) -> str:
    out: list[str] = []

    def metric(name: str, kind: str, help_text: str, series: list[tuple[str, int]]) -> None:
        out.append(f"# HELP {name} {help_text}")
        out.append(f"# TYPE {name} {kind}")
        out.extend(f"{name}{labels} {value}" for labels, value in series)

    metric("moderation_decisions_total", "counter", "Quyết định máy theo hành động và chế độ fallback.", [
        (f'{{action="{a}",degraded="{str(d).lower()}"}}', counts["decisions"].get((a, d), 0))
        for a in actions for d in (False, True)])
    metric("moderation_reviews_total", "counter", "Quyết định của moderator theo hành động.", [
        (f'{{action="{a}"}}', counts["reviews"].get(a, 0)) for a in review_actions])
    metric("moderation_cases", "gauge", "Số case theo trạng thái.", [
        (f'{{status="{s}"}}', counts["cases"].get(s, 0)) for s in CASE_STATUSES])
    metric("moderation_queue_length", "gauge", "Case đang chờ moderator.", [("", counts["cases"].get("open", 0))])
    metric("moderation_jobs", "gauge", "Số job theo trạng thái.", [
        (f'{{status="{s}"}}', counts["jobs"].get(s, 0)) for s in JOB_STATUSES])
    metric("moderation_model_loaded", "gauge", "1 nếu mô hình đã nạp.", [("", int(model_loaded))])
    metric("moderation_breaker_open", "gauge", "1 nếu circuit breaker không đóng.",
           [("", int(breaker_state != "closed"))])
    return "\n".join(out) + "\n"
