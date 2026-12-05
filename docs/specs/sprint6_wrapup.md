# Spec Sprint 6 - Hoàn thiện

Làm theo yêu cầu "hoàn thiện nốt" ngày 2026-12-03, không qua bước duyệt spec riêng; các lựa chọn dưới đây cần bạn xem lại.

## Đã làm
| Hạng mục kế hoạch | Mã |
|---|---|
| CI: lint, test, cổng chất lượng, build | `.github/workflows/ci.yml` (chưa chạy trên GitHub: repo chưa có remote) |
| Cổng chất lượng trên test vàng | `scripts/quality_gate.py`, `configs/quality.yaml` (mức để trống) |
| Đánh giá trên gold, đường ngưỡng | `scripts/eval_gold.py`, `scripts/threshold_report.py`, `docs/gold_workflow.md` |
| Prevalence và proactive rate | `scripts/prevalence.py`, `src/moderation/ops.py`, `POST /cases/{id}/report`, `GET /export/sample`, `GET /export/ops` |
| Bảng và biểu đồ từ results | `python tasks.py report` |
| Model card, sơ đồ | `docs/model_cards/ranker.md`, `docs/architecture.md` |
| Kịch bản demo, khung báo cáo, câu hỏi | `docs/demo_runbook.md`, `docs/report/` |

## Lựa chọn cần bạn xem
- Cổng chất lượng đọc file kết quả đã commit, vì gold không được đưa lên CI.
- Prevalence ước lượng trên mẫu ngẫu nhiên đều theo **nội dung** (không có dữ liệu lượt xem), khoảng Wilson.
- Proactive rate: trong nội dung moderator đã hạn chế (không tính quyết định đã bị đảo sau kháng nghị), phần quyết định đầu tiên của máy đã khác `ALLOW`. Để đo được phải thêm báo cáo của người dùng; báo cáo đưa nội dung đã cho qua vào hàng đợi.
- Schema DB lên phiên bản 4 (DB cũ bị từ chối).

## Bổ sung 2026-12-05 (theo mục tiêu "hoàn thiện nốt, tự đánh giá và tự sửa")
- Ngưỡng default/OFFENSIVE chọn trên ViHOS val: `scripts/choose_thresholds.py`, `results/threshold_selection_val.json`.
- Tự đánh giá cho thấy dải giữa (`DEMOTE`) trên test chỉ khoảng một nửa là độc hại; **không** chỉnh lại theo test.
- Vá chuẩn hóa rule (fullwidth, chữ giống hệt, chèn ký tự); mô hình chưa được vá.
- Đo gần-trùng: `results/near_duplicates_vihos.json`. Độ trễ lặp lại: `results/latency_service_local_repeats.json`; phát hiện và sửa worker giữ khóa ghi.
- Nháp chương thực nghiệm: mẫu `docs/report/draft_template.md`, bản điền số `results/report/report_draft.md` (AI soạn).
- Test vàng: **không làm.** Không có văn bản nguồn và AI không được gán nhãn vàng.

## Việc tay còn lại
Gán test vàng; duyệt rule và tiêu chuẩn; chọn ngưỡng; đặt mức cổng; ghi điều kiện đo độ trễ; viết chương thực nghiệm và nhận định; quay video; tập trả lời câu hỏi.

## Đã kiểm tra trong Docker (2026-12-05)
Demo kiểm duyệt end-to-end, strike, kháng nghị và báo cáo người dùng trong container; container `/rank`. Container và volume thử đã xóa.

## Chưa làm
PhoBERT trong service (slice 3.6): mã đã có (2026-12-05), chưa chạy với trọng số thật (cần tải từ Drive) và image chưa có torch.
