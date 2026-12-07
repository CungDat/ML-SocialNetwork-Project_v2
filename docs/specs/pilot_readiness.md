# Tiêu chí "dùng được thực tế" (thử nghiệm nội bộ nhỏ)

Người dùng yêu cầu ngày 2026-12-07: giao Antigravity làm đến khi ứng dụng thực tế được. Tài liệu này định nghĩa
điểm dừng. "Thực tế" ở đây là **pilot nội bộ, vài chục đến vài trăm người dùng, có người trực**, không phải
triển khai công khai.

## Xong khi (code làm được)
Gợi ý bảng tin:
- [ ] G1. Mạng xã hội thật đẩy được người dùng, quan hệ, bài đăng, lượt hiển thị và phản ứng vào service qua API;
      lưu bền (khởi động lại không mất); feature cập nhật ngay, cùng mã với offline.
- [ ] G2. Người dùng và bài mới (chưa có lịch sử, mô hình mô phỏng không đáng tin) vẫn có feed hợp lý; cách xếp
      đang dùng được ghi trong câu trả lời. Mô hình train trên mô phỏng **không** mặc định xếp cho người dùng thật.
- [ ] G3. Ghi log hiển thị (vị trí, cách xếp, thời điểm) đủ để sau này train và đánh giá trên dữ liệu pilot.
- [ ] G4. Có script train lại từ log pilot với chia theo thời gian; từ chối khi dữ liệu quá ít; đổi mô hình là
      việc của người.
- [ ] G5. Token cho endpoint ghi/đọc, giới hạn body và tần suất, xóa được dữ liệu của một người dùng.

Ghép hệ thống:
- [ ] H1. Bài đăng đi qua kiểm duyệt rồi mới vào feed; quyết định của người duyệt (và kháng nghị) cập nhật lại feed.
- [ ] H2. Một lệnh chạy cả hai service; script kiểm tra đầu-cuối: đăng bài, kiểm duyệt, xếp feed, phản ứng.
- [ ] H3. Tài liệu tích hợp cho người làm web/app (API, mã lỗi, ví dụ).

Kiểm duyệt:
- [ ] K1. Nhãn người duyệt và nhãn gán tay đưa được vào huấn luyện PhoBERT (chỉ train; không đụng gold_test).

## Không đạt được bằng code (việc của người, không được giả lập)
- Người dùng thật để có dữ liệu cho gợi ý; trước đó không có bằng chứng mô hình xếp hạng tốt với người thật.
- Gold nhiều câu vi phạm hơn (kể cả HATE) và một test mới; AI không gán.
- Duyệt rule, tiêu chuẩn cộng đồng, ngưỡng; chính sách lưu và xóa dữ liệu.
- Sửa Docker Desktop (cần người đồng ý), máy chủ triển khai, tên miền, HTTPS.

## Quy trình mỗi đợt
Antigravity viết trên nhánh riêng; Claude review, chạy test, chạy thử thật rồi mới gộp. Hết hạn mức hoặc một mục
không đạt sau hai lần sửa thì dừng và báo người dùng. Không đợt nào được đụng `data/gold`, ngưỡng, rule,
`placeholder_cap.allow_auto_remove`, hay đổi mô hình đang dùng.
