"""Giao diện gán nhãn vàng, chạy trên máy bạn: python tasks.py label --annotator a | b | final

Mỗi người chỉ thấy bảng của mình; không có gợi ý của máy. "final" dùng sau khi ghép để chốt câu bất đồng.
Câu bình luận chỉ hiển thị dạng văn bản thuần.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.common.config import ROOT, load_config  # noqa: E402
from src.moderation import labeling  # noqa: E402

cfg = load_config("gold")
path = Path(os.environ.get("GOLD_FILE") or ROOT / cfg["paths"]["to_label"])
who = os.environ.get("GOLD_ANNOTATOR", "")
GUIDE = {"CLEAN": "bình thường, kể cả chê hay bất đồng", "OFFENSIVE": "xúc phạm người, không dựa trên danh tính",
         "HATE": "công kích theo nhóm/danh tính, hoặc đe dọa bạo lực"}

st.set_page_config(page_title="Gán nhãn vàng")
st.title("Gán nhãn vàng")
if who not in (*labeling.ANNOTATORS, "final"):
    st.error("Chạy bằng: python tasks.py label --annotator a (hoặc b, final)")
    st.stop()
st.sidebar.text("\n\n".join(f"{k}: {v}" for k, v in GUIDE.items()))
st.sidebar.caption("Đọc docs/community_standards.md. Phân vân: chọn nhãn nhẹ hơn và đánh dấu.")

try:
    if who == "final":
        import pandas as pd

        base = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
        differ = labeling.disagreements(base)
        todo = differ[differ["final_label"] == ""]
        if not len(todo):
            st.success(f"Không còn câu bất đồng nào chưa chốt ({len(differ)} câu từng bất đồng).")
            st.stop()
        row = todo.iloc[0]
        st.caption(f"Còn {len(todo)} câu bất đồng chưa chốt.")
        st.text(row["text"])
        st.text(f"Người a: {row['label_a']}   |   Người b: {row['label_b']}\n{row['notes']}")
        position = None
    else:
        sheet = labeling.load_sheet(path, who)
        done = int((sheet["label"] != "").sum())
        st.progress(done / len(sheet), text=f"Người {who}: {done}/{len(sheet)} câu")
        first = labeling.next_unlabeled(sheet)
        back = st.session_state.get("goto")
        position = back if back is not None else first
        if position is None:
            st.success("Bạn đã gán xong. Khi cả hai người xong: python tasks.py merge-gold")
            st.stop()
        row = sheet.iloc[position]
        st.caption(f"Câu {position + 1}" + (f" (đã gán: {row['label']})" if row["label"] else ""))
        st.text(row["text"])
except ValueError as e:
    st.error("Không đọc được bảng.")
    st.text(str(e))
    st.stop()

item = row["id"]
ambiguous = st.checkbox("Phân vân", key=f"amb-{item}") if who != "final" else False
note = st.text_input("Ghi chú (tùy chọn)", key=f"note-{item}") if who != "final" else ""
for column, label in zip(st.columns(3), cfg["labels"]):
    if column.button(label, key=f"label-{label}", use_container_width=True):
        if who == "final":
            labeling.resolve(path, item, label)
        else:
            labeling.record(path, who, item, label, ambiguous, note)
            st.session_state["goto"] = None
        st.rerun()
if who != "final" and position and st.button("Quay lại câu trước", key="back"):
    st.session_state["goto"] = position - 1
    st.rerun()
