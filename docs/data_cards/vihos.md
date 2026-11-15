# Data card: ViHOS (Vietnamese Hate and Offensive Spans)

## Nguồn
- GitHub: https://github.com/phusroyal/ViHOS (nhánh `master`)
- Hugging Face: https://huggingface.co/datasets/phusroyal/ViHOS
- Paper: arXiv 2301.10186, "ViHOS: Hate Speech Spans Detection for Vietnamese"
- Tải về: file CSV lấy trực tiếp từ GitHub `raw` (train.csv, dev.csv, test.csv), lưu tại `data/raw/vihos/` (git-ignored).

## Giấy phép
- MIT, file `LICENSE` trong repo (Copyright 2023 Phu Hoang Gia). HF ghi `license: mit`, khớp.
- Không có hạn chế nghiên cứu hay phân phối bổ sung.
- Repo có cảnh báo: dữ liệu chứa bình luận thô tục, xúc phạm.

## Kích thước và cấu trúc
File gốc: `train.csv` 8.844 dòng, `dev.csv` 1.106 dòng, `test.csv` 1.106 dòng (tổng 11.056).

Sau `clean_dataframe` và `make_splits` (số liệu từ `results/vihos_splits.json`, sinh bởi `scripts/build_vihos_splits.py`):

| Split | Số dòng | Số độc hại | Tỷ lệ độc hại |
|---|---|---|---|
| train | 7.545 | 3.712 | 49,2% |
| val | 1.617 | 795 | 49,2% |
| test | 1.617 | 796 | 49,2% |

Làm sạch: 22 dòng bị loại vì độ dài, 10 nhóm trùng khóa có nhãn mâu thuẫn bị loại toàn bộ, 172 dòng trùng khóa bị bỏ. Đầu ra 10.779 dòng.

Lưu ý: split chung của ViHOS không được giữ. Dự án gộp cả ba file rồi chia lại bằng `make_splits` để tuân thủ quy tắc không rò rỉ trong CLAUDE.md. Số liệu không so trực tiếp được với paper gốc.

Cột: `content` (văn bản), `index_spans` (danh sách chỉ số ký tự/âm tiết của span bị xúc phạm; `[]` nếu không có).

## Nhãn
- Nhãn gốc là span do người gán.
- **Nhãn cấp câu (giả định của dự án):** câu có `index_spans` không rỗng = độc hại (1); còn lại = sạch (0). Đây là suy diễn, không phải nhãn gốc của ViHOS.
- Quy mô nhỏ hơn VOZ-HSD, nhưng nhãn là người gán.

## Hạn chế
- Nhãn câu được suy từ span, có thể khác với cách gán nhãn câu trực tiếp (ví dụ câu chỉ mang ý xúc phạm không có từ cụ thể).
- Dữ liệu có thể không đại diện cho toàn bộ mạng xã hội Việt Nam (domain shift khi áp dụng lên dữ liệu khác).
- Tỷ lệ độc hại khoảng 48% không khớp với tỷ lệ thật trên nền tảng. Không dùng để ước tính prevalence.

## Cách dùng trong dự án
- Train, dev, test theo split có sẵn của ViHOS.
- Không gộp hay trộn với VOZ-HSD khi huấn luyện.
