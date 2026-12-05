"""Chuẩn bị một nguồn bình luận đã tải cho test vàng: chỉ giữ văn bản, che số điện thoại, email, link và tên
đứng đầu câu (thường là người được nhắc). Bỏ mọi cột khác, kể cả nhãn có sẵn.

python scripts/prepare_gold_source.py --source <csv> --out <csv> --name <tên nguồn>
Che theo mẫu nên có thể sót tên ở giữa câu hoặc biệt danh: đọc lướt trước khi chia sẻ. Không ghi đè.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402

URL = re.compile(r"(?:https?://|www\.)\S+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.\w+)+")
PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .\-]?\d){8,10}(?!\d)")
# Họ phổ biến của người Việt: tên bắt đầu bằng một họ và gồm 2-5 từ viết hoa đầu câu
SURNAMES = ("Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô",
            "Dương", "Lý", "Đào", "Đinh", "Lâm", "Trịnh", "Mai", "Cao", "Lương", "Tạ", "Hà", "Trương", "Đoàn",
            "Chu", "Quách", "Phùng", "Vương", "Triệu", "Thái", "Tô", "Kiều", "La", "Lưu", "Nghiêm", "Khổng")

# Họ cũng là từ thường hoặc địa danh ("Hà Nội", "Mai Mình"): cần ít nhất 3 từ mới coi là tên
ALSO_ORDINARY_WORDS = {"Hà", "Mai", "La", "Cao", "Thái", "Chu", "Lương", "Dương", "Tô", "Lý", "Hồ", "Đào", "Vương"}


def _capitalised(word: str) -> bool:
    return word.isalpha() and word[0].isupper() and word[1:].islower()


def _mask_leading_name(text: str) -> str:
    words = text.split(" ")
    if not words or words[0] not in SURNAMES:
        return text
    n = 1
    while n < min(len(words), 5) and _capitalised(words[n]):
        n += 1
    needed = 3 if words[0] in ALSO_ORDINARY_WORDS else 2
    return " ".join(["@user", *words[n:]]) if n >= needed else text


def mask(text: str) -> str:
    text = URL.sub("urltoken", text)
    text = EMAIL.sub("emailtoken", text)
    text = PHONE.sub("phonetoken", text)
    return _mask_leading_name(text)


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--text-col", default="text")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True, help="tên ngắn của nguồn (a-z0-9_)")
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists() or not re.fullmatch(r"[a-z0-9_]+", a.name):
        print(f"Từ chối: {out} đã tồn tại hoặc tên nguồn không hợp lệ.", file=sys.stderr)
        return 2
    df = pd.read_csv(a.source, encoding="utf-8", dtype=str, keep_default_na=False)
    if a.text_col not in df.columns:
        print(f"LỖI: không có cột {a.text_col}; có {list(df.columns)}", file=sys.stderr)
        return 1
    raw = df[a.text_col].str.replace(r"\s+", " ", regex=True).str.strip()
    kept = raw[raw != ""]
    masked = kept.map(mask)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": masked}).to_csv(out, index=False, encoding="utf-8")
    write_report(f"gold_source_{a.name}", {
        "n_rows": int(len(df)), "n_empty": int((raw == "").sum()), "n_kept": int(len(kept)),
        "n_masked_rows": int((masked != kept).sum()),
    }, meta={"dataset": f"gold_source_{a.name}", "split": "source", "synthetic": False})
    print(f"Written: {out} ({len(kept)} câu, {int((masked != kept).sum())} câu có che)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
