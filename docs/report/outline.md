# Khung báo cáo phần AI

Đây là khung và chỗ lấy bằng chứng. **Nhận định, kết luận và chương thực nghiệm do bạn viết.** Số liệu lấy từ `results/report/tables.md` (tạo bằng `python tasks.py report`), không gõ tay.

| Chương | Nội dung cần viết | Bằng chứng trong repo |
|---|---|---|
| Bài toán và phạm vi | hai module; phần đã cắt | `docs/PLAN_6_TUAN.md` |
| Dữ liệu | nguồn, giấy phép, cách suy nhãn, phần không dùng và lý do | `docs/data_cards/`, `results/vihos_splits.json`, `results/voz_analysis.json` |
| Thiết kế kiểm duyệt | nhị phân + rule, vùng tin cậy, thang hành động | `docs/architecture.md`, `docs/specs/sprint2_decision_engine.md` |
| Hệ thống | service, hàng đợi, fallback, vòng phản hồi, kháng nghị | `docs/specs/sprint3_moderation_service.md`, `docs/specs/sprint4_feedback_and_simulation.md` |
| Thực nghiệm kiểm duyệt | mô hình nền, PhoBERT (một seed), hiệu chỉnh, né tránh, prevalence | `results/report/`, `results/comparison.md` |
| Đánh giá trên gold | **chưa có số: cần gán nhãn** | `docs/community_standards.md`, `docs/data_cards/gold.md` |
| Độ trễ | điều kiện đo (bạn ghi), nhận định | `results/latency_service_local.json`, `results/latency_service_docker.json` |
| Newsfeed (MÔ PHỎNG) | bộ sinh, chống vòng tròn, 5 seed, ablation, lỗi đã sửa | `docs/data_cards/newsfeed_sim.md`, `results/simulated/` |
| Hạn chế | xem danh sách dưới | `docs/REVIEW_2026-11-15.md` |

## Hạn chế phải nêu
- Chỉ đo trên ViHOS cho đến khi có gold; prevalence của tập test không phải của nền tảng thật.
- PhoBERT một seed; số đang báo cáo là lần train lại trên CPU (lần Colab trước xem lịch sử git).
- Quyền đối với văn bản gốc của ViHOS chưa xác minh.
- Newsfeed hoàn toàn mô phỏng; số test của lần chạy lỗi đã được xem trước khi sửa.
- Một token moderator chung; `/moderate` và `/rank` không xác thực.
- Prevalence đo theo nội dung, không theo lượt xem.

## Cần ghi khi đo độ trễ (bạn điền)
Máy, nguồn điện, tải nền, số lần đo, ngày.
