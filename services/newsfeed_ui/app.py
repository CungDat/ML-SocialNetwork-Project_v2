"""Giao diện demo gợi ý bảng tin (Streamlit). Chạy: python tasks.py ui-feed.

Mọi dữ liệu hiển thị là DỮ LIỆU MÔ PHỎNG. Văn bản người dùng nhập chỉ hiển thị bằng st.text().
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from services.newsfeed_ui import client as ui_client  # noqa: E402
from services.newsfeed_ui.client import DEFAULT_MOD_URL, DEFAULT_REC_URL, UiError  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402

ACTIONS = tuple(load_policy()["actions"])
GROUP_LABELS = {
    "friendship": "Quan hệ bạn bè",
    "author_history": "Lịch sử với tác giả",
    "topic": "Chủ đề quan tâm",
    "popularity": "Độ phổ biến của bài",
    "freshness": "Độ mới của bài",
    "viewer_activity": "Mức độ tương tác của người xem",
}


def _format_facts(facts: dict) -> str:
    friend = "Bạn bè" if facts.get("is_friend") else "Không phải bạn"
    return (
        f"Tác giả #{facts.get('author_id')} ({friend}) | "
        f"Chủ đề #{facts.get('topic')} | "
        f"Tuổi: {facts.get('post_age_h', 0):.1f}h | "
        f"Click: {facts.get('post_clicks', 0)}"
    )


def _format_reasons(reasons: list[dict]) -> str:
    if not reasons:
        return "Không có giải thích đóng góp (chế độ mới nhất hoặc fallback)."
    parts = [
        f"{GROUP_LABELS.get(r['group'], r['group'])} ({r['contribution']:+.3f})"
        for r in reasons
    ]
    return "Lý do chính: " + "; ".join(parts)


def _render_feed_items(items: list[dict], show_reasons: bool, show_score: bool = True) -> None:
    if not items:
        st.info("Không có bài viết nào trong feed.")
        return
    for rank_idx, item in enumerate(items, start=1):
        badge = " [DEMOTE]" if item.get("demoted") else ""
        # Xếp theo thời gian thì "điểm" chỉ là mốc giây, không đáng hiển thị
        score = f"  |  điểm: {item['score']:.4f}" if show_score else ""
        st.text(f"#{rank_idx}  Bài #{item['post_id']}{score}{badge}")
        if "facts" in item:
            st.caption(_format_facts(item["facts"]))
        if show_reasons and "reasons" in item:
            st.caption(_format_reasons(item["reasons"]))


def _ask_moderation(client, mod_url: str) -> None:
    """Callback: chạy trước khi vẽ lại, nên đặt được giá trị cho ô chọn hành động."""
    text = st.session_state.get("mod_text", "")
    if not text.strip():
        st.session_state["mod_message"] = ("warning", "Hãy nhập văn bản trước khi gọi /moderate.", "")
        return
    try:
        res = client.moderate_text(text, content_id=f"post-{st.session_state.get('mod_post_id')}")
    except UiError as e:
        st.session_state["mod_message"] = (
            "error", f"Không gọi được Moderation Service (kiểm tra service ở {mod_url}): {e}", "")
        return
    action = str(res.get("action", ""))
    if action in ACTIONS:
        st.session_state["mod_action"] = action
    detail = f"Văn bản đã gửi: {text}\nChi tiết: label={res.get('label')}, p_toxic={res.get('p_toxic')}"
    st.session_state["mod_message"] = ("success", f"Moderation service trả về hành động: {action}", detail)


def main() -> None:
    st.set_page_config(page_title="Newsfeed Demo (DỮ LIỆU MÔ PHỎNG)", layout="wide")
    st.warning(
        "DỮ LIỆU MÔ PHỎNG — Toàn bộ người dùng, bài viết, chủ đề và điểm xếp hạng dưới đây "
        "đều đến từ bộ mô phỏng, không phải dữ liệu mạng xã hội thật."
    )
    st.title("Demo Gợi ý Bảng tin (Newsfeed Ranking)")

    rec_url = st.sidebar.text_input(
        "URL Recommendation Service",
        value=os.environ.get("REC_SERVICE_URL", DEFAULT_REC_URL),
        key="rec_url",
    )
    mod_url = st.sidebar.text_input(
        "URL Moderation Service (tùy chọn)",
        value=os.environ.get("MOD_SERVICE_URL", DEFAULT_MOD_URL),
        key="mod_url",
    )
    user_id = int(st.sidebar.number_input("Người dùng (user_id)", min_value=0, value=0, step=1, key="user_id"))
    limit = int(st.sidebar.slider("Số bài hiển thị (limit)", min_value=1, max_value=30, value=10, key="limit"))
    use_div = st.sidebar.checkbox("Bật trần đa dạng", value=False, key="use_diversity")
    max_per_author: int | None = None
    max_per_topic: int | None = None
    if use_div:
        max_per_author = int(
            st.sidebar.number_input("Tối đa bài / tác giả", min_value=1, max_value=20, value=2, step=1,
                                    key="max_per_author")
        )
        max_per_topic = int(
            st.sidebar.number_input("Tối đa bài / chủ đề", min_value=1, max_value=20, value=4, step=1,
                                    key="max_per_topic")
        )

    client = ui_client.make_client(rec_url, mod_url)
    try:
        health = client.health()
        st.caption(
            f"Trạng thái service: {health.get('status')} | mô hình: {health.get('model')} | "
            f"mốc lịch sử as_of: {health.get('as_of')} | dữ liệu mô phỏng: {health.get('simulated')}"
        )
    except UiError as e:
        st.error(f"Không kết nối được tới Recommendation Service: {e}")
        return

    try:
        model_feed = client.rank(
            user_id, limit=limit, explain=True,
            max_per_author=max_per_author, max_per_topic=max_per_topic, ranker="model",
        )
        newest_feed = client.rank(
            user_id, limit=limit, explain=True,
            max_per_author=max_per_author, max_per_topic=max_per_topic, ranker="newest",
        )
    except UiError as e:
        st.error(f"Lỗi khi gọi /rank: {e}")
        return

    col_model, col_newest = st.columns(2)
    with col_model:
        st.subheader("Feed LambdaMART (kèm giải thích)")
        if model_feed.get("degraded"):
            st.warning("Mô hình đang ở chế độ fallback (mới nhất).")
        _render_feed_items(model_feed.get("items", []), show_reasons=True,
                           show_score=not model_feed.get("degraded"))

    with col_newest:
        st.subheader("Feed Mới nhất (ranker='newest')")
        _render_feed_items(newest_feed.get("items", []), show_reasons=False, show_score=False)

    st.divider()
    st.subheader("Kiểm duyệt tác động lên feed")
    feed_posts = [int(it["post_id"]) for it in model_feed.get("items", [])]
    if not feed_posts:
        st.info("Không có bài nào trong feed để thử tác động kiểm duyệt.")
        return

    selected_post = st.selectbox("Chọn một bài trong feed LambdaMART", options=feed_posts, key="mod_post_id")
    if "mod_action" not in st.session_state:
        st.session_state["mod_action"] = "DEMOTE"
    chosen_action = st.selectbox("Hành động kiểm duyệt áp lên bài đã chọn", options=list(ACTIONS),
                                 key="mod_action")

    st.text_area("Hoặc nhập văn bản mẫu để gọi /moderate thật (tùy chọn)", value="", key="mod_text")
    st.button("Gọi /moderate để lấy hành động thật", key="btn_moderate",
              on_click=_ask_moderation, args=(client, mod_url))
    message = st.session_state.pop("mod_message", None)
    if message:
        kind, headline, detail = message
        getattr(st, kind)(headline)
        if detail:
            st.text(detail)  # văn bản người dùng nhập: chỉ hiển thị thô

    if st.button("Xếp lại với kiểm duyệt", key="btn_rerank_mod"):
        cands = [
            {"post_id": pid, "moderation_action": (None if chosen_action == "ALLOW" else chosen_action)
             if pid == selected_post else None}
            for pid in feed_posts
        ]
        try:
            reranked = client.rank(
                user_id, limit=limit, explain=True,
                max_per_author=max_per_author, max_per_topic=max_per_topic,
                ranker="model", candidates=cands,
            )
            st.info(
                f"Đã áp {chosen_action} lên bài #{selected_post} | "
                f"Số bài bị loại bởi kiểm duyệt: {reranked.get('n_removed_by_moderation', 0)}"
            )
            _render_feed_items(reranked.get("items", []), show_reasons=True)
        except UiError as e:
            st.error(f"Lỗi khi xếp lại với kiểm duyệt: {e}")


if __name__ == "__main__":
    main()
