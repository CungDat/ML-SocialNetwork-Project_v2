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
| train | 7.619 | 3.726 | 48,9% |
| val | 1.633 | 798 | 48,9% |
| test | 1.633 | 799 | 48,9% |

Làm sạch (khóa chính xác giữ dấu tiếng Việt, xem `src/data/preprocess.py`): 22 dòng bị loại vì độ dài; 8 nhóm trùng khóa có nhãn mâu thuẫn, tổng 16 dòng bị loại toàn bộ; 133 dòng trùng khóa bị bỏ; 0 dòng bị loại vì khóa rỗng (văn bản chỉ có emoji/dấu câu được giữ). Đầu ra 10.885 dòng. Thống kê cộng khớp: 11.056 = 10.885 + 22 + 16 + 133.

Gần-trùng giữa các split theo khóa rộng (bỏ dấu, gõ không dấu): train&val 8, train&test 8, val&test 0 khóa. Chỉ báo cáo, không loại.

Số liệu ở bảng này thay thế bản trước (7.545/1.617/1.617) vì logic làm sạch đã sửa (REVIEW F-06, F-07). Hai bản không so sánh trực tiếp được.

Lưu ý: split chung của ViHOS không được giữ. Dự án gộp cả ba file rồi chia lại bằng `make_splits` để tuân thủ quy tắc không rò rỉ trong docs/QUY_TAC_DU_AN.md. Số liệu không so trực tiếp được với paper gốc.

Cột: `content` (văn bản), `index_spans` (danh sách chỉ số ký tự/âm tiết của span bị xúc phạm; `[]` nếu không có).

## Nhãn
- Nhãn gốc là span do người gán.
- **Nhãn cấp câu (giả định của dự án):** câu có `index_spans` không rỗng = độc hại (1); còn lại = sạch (0). Đây là suy diễn, không phải nhãn gốc của ViHOS.
- Quy mô nhỏ hơn VOZ-HSD, nhưng nhãn là người gán.

## Quyền đối với văn bản gốc (chưa xác minh)
Giấy phép MIT là của kho mã và nhãn do nhóm tác giả công bố. Quyền sử dụng và quyền riêng tư đối với chính các bình luận mạng xã hội gốc **chưa được dự án xác minh** (REVIEW F-28). Ghi điểm này trong báo cáo; không công bố lại văn bản.

## Vai trò trong thiết kế
Chỉ huấn luyện mô hình **nhị phân** (clean/toxic). ViHOS không cung cấp nhãn OFFENSIVE vs HATE (chưa kiểm chứng ViHOS có tách loại span hay không; xem REVIEW mục 7). HATE do rule và gán tay quyết định.

## Hạn chế
- Nhãn câu được suy từ span, có thể khác với cách gán nhãn câu trực tiếp (ví dụ câu chỉ mang ý xúc phạm không có từ cụ thể).
- Dữ liệu có thể không đại diện cho toàn bộ mạng xã hội Việt Nam (domain shift khi áp dụng lên dữ liệu khác).
- Tỷ lệ độc hại khoảng 48% không khớp với tỷ lệ thật trên nền tảng. Không dùng để ước tính prevalence.

## Cách dùng trong dự án
- Gộp ba file gốc rồi chia lại bằng `make_splits` (xem mục Kích thước và cấu trúc); không dùng split có sẵn của ViHOS.
- Không gộp hay trộn với VOZ-HSD khi huấn luyện.
