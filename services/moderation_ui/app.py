"""Giao diện duyệt. Chạy: python tasks.py ui   (service phải đang chạy; chỉ mở ở máy cục bộ).

Văn bản của người dùng (và mọi chuỗi do client gửi) CHỈ hiển thị bằng st.text: không diễn giải markdown/HTML,
nên link hay ảnh trong bài không được tải. Không đưa chuỗi đó vào nhãn nút hay thông báo.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402
from services.moderation_ui import client as api  # noqa: E402

cfg = load_config("service")
st.set_page_config(page_title="Duyệt nội dung")
st.title("Duyệt nội dung")

url = os.environ.get("MODERATION_URL", cfg["ui"]["url"])  # chỉ đổi qua biến môi trường: token được gửi tới đây
token = os.environ.get(cfg["auth"]["token_env"], "")
if not token:
    token = st.sidebar.text_input("Token moderator", type="password", key="token")
if not token:
    st.info("Nhập token moderator ở thanh bên (hoặc đặt biến môi trường trước khi chạy).")
    st.stop()
moderator_id = st.sidebar.text_input("Tên moderator", key="moderator_id",
                                     max_chars=cfg["review"]["max_moderator_id_chars"])

client = api.make_client(url, token)
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"))
try:
    health = client.health()
except api.UiError as e:
    st.error(str(e))
    st.stop()
st.sidebar.text(f"Mô hình: {health['model']} ({health['model_version']})\n"
                f"Ngưỡng: {health['thresholds_status']}\nJob chờ: {health['jobs']['pending']}")

queue_tab, metrics_tab = st.tabs(["Hàng đợi", "Số đếm"])


def show_decision(decision: dict) -> None:
    p = "không có" if decision["p_toxic"] is None else f"{decision['p_toxic']:.3f}"
    st.text(f"Máy: {decision['action']} · {decision['label']} · vùng {decision['zone']} · P(độc hại) {p}"
            f"{' · FALLBACK (mô hình không dùng được)' if decision['degraded'] else ''}")
    for hit in decision["trace"].get("rule_hits", []):
        st.text(f"Rule {hit['rule_id']} ({hit['label']}): {hit['matched_text']}")


with queue_tab:
    try:
        size = cfg["ui"]["page_size"]
        page = st.number_input("Trang", min_value=1, value=1, step=1)
        queue = client.queue(size, (int(page) - 1) * size)
        if queue["total"] == 0:
            st.success("Hàng đợi trống.")
        elif not queue["items"]:
            st.info("Trang này không có case.")
        else:
            st.caption(f"{queue['total']} case đang chờ, xếp theo ưu tiên.")
            by_id = {item["case_id"]: item for item in queue["items"]}
            case_id = st.selectbox(
                "Case", list(by_id), key="case",
                format_func=lambda i: (f"#{i} · {by_id[i]['action']} · {by_id[i]['label']} · "
                                       f"ưu tiên {by_id[i]['priority']:.2f}"))
            case = client.case(case_id)
            st.subheader(f"Case #{case_id}")
            st.text(f"content_id: {case['content_id']} (bản {case['content_version']})")
            st.text(case["text"])
            show_decision(case["decisions"][-1])
            with st.form(f"review-{case_id}"):
                action = st.selectbox("Hành động", cfg["review"]["actions"], index=None, key=f"action-{case_id}")
                label = st.selectbox("Nhãn", load_policy()["labels"], index=None, key=f"label-{case_id}")
                reason = st.text_area("Lý do", key=f"reason-{case_id}", max_chars=cfg["review"]["max_reason_chars"])
                submitted = st.form_submit_button("Ghi quyết định")
            if submitted:
                if not (moderator_id.strip() and action and label and reason.strip()):
                    st.error("Cần đủ: tên moderator (thanh bên), hành động, nhãn và lý do.")
                else:
                    client.review(case_id, action, label, reason, moderator_id)
                    st.session_state["flash"] = f"Đã ghi quyết định cho case #{case_id}."
                    st.rerun()
    except api.UiError as e:
        st.error("Không thực hiện được.")
        st.text(str(e))

with metrics_tab:
    try:
        if health["jobs"]["dead"]:
            st.warning(f"{health['jobs']['dead']} job đã bỏ cuộc: nội dung tương ứng có thể CHƯA được kiểm duyệt.")
            if st.button("Đưa lại vào hàng xử lý", key="requeue"):
                st.session_state["flash"] = f"Đã đưa lại {client.requeue()} job."
                st.rerun()
        st.dataframe([{"số đếm": n, "nhãn": labels, "giá trị": v} for n, labels, v in client.metrics()],
                     hide_index=True)
    except api.UiError as e:
        st.error("Không đọc được số đếm.")
        st.text(str(e))
