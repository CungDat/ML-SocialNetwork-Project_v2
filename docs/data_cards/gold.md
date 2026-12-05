# Data card: test vàng (gold)

**Trạng thái (2026-12-05): CHƯA CÓ DỮ LIỆU, CHƯA CÓ NHÃN.** Chỉ có công cụ và tiêu chuẩn nháp. AI được yêu cầu "tự đánh giá" nhưng không tạo văn bản và không gán nhãn vàng; ngưỡng tạm chọn trên ViHOS val.

## Mục đích
Đo mô hình trên nguồn khác ViHOS (domain shift), chọn ngưỡng (gold_dev) và đánh giá cuối (gold_test).

## Cần người điền khi có dữ liệu
- Nguồn và quyền sử dụng: (chưa chọn)
- Thời gian thu thập, cách lấy mẫu: (chưa)
- Người gán nhãn, số người: (chưa)
- Kappa: lấy từ file do `scripts/kappa.py` ghi, không gõ tay
- Kích thước và phân bố nhãn: lấy từ file do `scripts/split_gold.py` ghi

## Quy trình
1. `python scripts/make_gold_template.py --source <file.csv>`
2. Hai người gán độc lập theo `docs/community_standards.md` (bản nháp, cần duyệt trước).
3. `python scripts/kappa.py`, giải quyết bất đồng trong cột `final_label`.
4. `python scripts/split_gold.py`

## Ràng buộc
- Không lấy từ ViHOS hay VOZ-HSD. Không dùng AI gán nhãn vàng.
- Dữ liệu thật chứa thông tin cá nhân: giữ trong `data/gold/` (git-ignore), ẩn danh trước khi công bố.
