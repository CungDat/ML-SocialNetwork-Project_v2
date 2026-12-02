# Data card: nhãn phản hồi từ moderator

**Trạng thái (2026-12-02): có công cụ xuất, CHƯA CÓ nhãn thật nào.**

## Nguồn
Quyết định của moderator trên hàng đợi của moderation service. Xuất bằng `python scripts/export_labels.py` (qua `GET /export/labels`, cần token) vào `data/processed/feedback/` (git-ignore), kèm manifest có sha256 và thống kê.

## Nhãn
Nhãn gốc CLEAN / OFFENSIVE / HATE (cột `moderation_label`); nhãn train nhị phân theo `configs/feedback.yaml`.

## Lọc
Theo thứ tự, mọi dòng bị loại đều được đếm:
1. `moderator_id` thử nghiệm (danh sách trong cấu hình), trừ khi xuất bằng `--demo`.
2. Độ dài ngoài giới hạn sau khi làm sạch như dữ liệu train.
3. Trùng khóa chính xác hoặc khóa rộng với val, test ViHOS, hoặc các file gold đang có.
4. Trùng khóa mà nhãn nhị phân mâu thuẫn: loại cả nhóm.
5. Trùng khóa: giữ review mới nhất.

## Hạn chế
- **Thiên lệch chọn mẫu:** chỉ nội dung từng vào hàng đợi mới có nhãn, phần lớn do mô hình gắn cờ.
- `moderator_id` do client tự khai; một token chung. Không đo được độ đồng thuận giữa moderator.
- **Không phải test vàng**, không dùng để đánh giá.
- Chứa văn bản người dùng: không commit, không công bố.
- Lọc theo khóa không bắt được câu gần giống nhưng khác chữ.
- Gold được loại theo file có trên máy lúc xuất; thêm gold sau đó thì phải xuất lại.
