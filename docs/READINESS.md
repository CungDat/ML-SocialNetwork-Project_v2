# Đánh giá mức sẵn sàng chạy thực tế (rà soát 2026-12-06)

Tự rà soát bởi AI, theo từng mốc. Không có con số đo mới gõ tay ở đây; số liệu nằm ở `results/` (quy tắc 1 của CLAUDE.md).

## Kết luận
| Mục đích | Kết luận |
|---|---|
| Demo, bảo vệ đồ án, chạy trên máy cá nhân | **Sẵn sàng** |
| Pilot nội bộ, lưu lượng thấp, có người trực | **Chỉ để thu dữ liệu**: mô hình không đạt cổng chất lượng trên gold_test |
| Production công khai, nội dung người dùng thật | **Chưa sẵn sàng** (mục "Chặn production") |

## Rà soát theo mốc
| Mốc | Trạng thái | Nhận xét |
|---|---|---|
| Sprint 1: dữ liệu, baseline | Xong | Train/test chính trên ViHOS; chống rò rỉ có test. Đã đo ngoài miền trên gold người gán: **không đạt cổng chất lượng** (mục cuối). |
| Sprint 2: decision engine | Xong | Rule HATE và từ điển là **bản nháp AI, người chưa duyệt**. Chống lách luật cơ bản có, còn khoảng hở đã khai báo (`configs/adversarial.yaml: known_gaps`, bỏ dấu). |
| Sprint 3: moderation service | Xong, đã vá khi rà soát | Hàng đợi, retry, dead-letter, idempotency, fallback rule-only, breaker. Rà soát này **thêm**: giới hạn body (413), token tùy chọn cho endpoint backend, nâng schema DB có sao lưu. |
| Sprint 4: vòng phản hồi, strike/kháng nghị | Xong | Chỉ strike từ quyết định REMOVE của người; ứng viên không tự thành bản đang dùng. Chưa có xóa dữ liệu theo yêu cầu. |
| Sprint 5: newsfeed | Xong trên dữ liệu **mô phỏng** | Kết quả chỉ nói được về trình mô phỏng, không về người dùng thật (`results/simulated/`). Không đủ để triển khai thực. |
| Công cụ gold, báo cáo | Xong phần công cụ | Nhãn gold **chưa có** (việc của người). Báo cáo là bản nháp AI. |

## Khảo sát khi rà soát
- **Tải đồng thời** (16/32/64 luồng, service thật, DB tạm, 1/3 request cùng khóa giữa các luồng): không có lỗi HTTP, DB nhất quán (mọi case có quyết định, không trùng case), thông lượng một tiến trình cỡ vài chục request/giây; đuôi độ trễ lên tới vài giây ở 32 đến 64 luồng, khoảng 1% quyết định `degraded` (`scorer_busy`) và được chấm lại bởi worker. Đủ cho pilot nhỏ; không đủ cho lưu lượng lớn mà không thêm tiến trình/DB riêng. Số đo cố định đã commit: `results/latency_service_local_repeats.json`.
- **Lỗi tìm thấy và đã sửa trong đợt rà soát này:** body không giới hạn (đã chặn), endpoint backend không xác thực (thêm token tùy chọn), DB cũ chỉ bị từ chối (thêm nâng cấp có sao lưu). Test: `tests/test_hardening.py`.

## Điều kiện cho pilot
1. Đặt `MODERATOR_TOKEN` và `BACKEND_TOKEN`; không mở cổng ra Internet; đặt sau reverse proxy có rate limit.
2. Giữ `placeholder_cap.allow_auto_remove: false` (`configs/service.yaml`): mọi quyết định gỡ đều qua người duyệt.
3. Không coi mô hình là lưới lọc duy nhất: trên nguồn PTIT nó bỏ sót phần lớn câu độc hại trong gold_test; cần nút báo cáo của người dùng và người trực.
4. Quyết định chính sách lưu trữ/xóa văn bản người dùng (DB đang giữ nguyên văn; xem `docs/OPERATIONS.md`).
5. Có người trực xem `/health` và hàng đợi review.

## Chặn production
- Gold quá nhỏ về số câu độc hại và không có câu HATE: chưa biết đủ về độ chính xác thật.
- Trên gold_test, recall lớp độc hại dưới mức tối thiểu đã đặt trước.
- Newsfeed chỉ kiểm chứng trên dữ liệu mô phỏng.
- Không xác thực người dùng cuối, không rate limit, một tiến trình + SQLite. Che dữ liệu quá hạn đã có (`python tasks.py redact`) nhưng mặc định tắt.
- PhoBERT là mô hình mặc định của service; ảnh Docker chưa có torch nên Docker vẫn dùng TF-IDF.
- Repo đã có remote riêng trên GitHub; kết quả CI ở đó chưa được kiểm.

## Việc chỉ người làm được
Bổ sung gold có nhiều câu vi phạm hơn (kể cả HATE), đọc và sửa báo cáo nháp, quay video demo, quyết định có chuyển service sang PhoBERT (và chọn ngưỡng trên gold_dev của nó), chạy PhoBERT nhiều seed.

## Đánh giá lại sau khi vá (2026-12-06)
- `python tasks.py test`: toàn bộ xanh sau các sửa.
- Demo end-to-end (`scripts/demo_e2e.py`) chạy xanh trên service cục bộ có bật cả hai token; gọi `/moderate` không token nhận 401.
- Demo trong Docker: build lại ảnh, `docker compose up --wait` healthy, `scripts/demo_e2e.py` xanh với cả hai token, `/health` báo `backend_auth: true`, `/moderate` không token nhận 401. Docker Desktop phải đổi tên ba thư mục socket cũ (`run`, `docker-secrets-engine`, rồi `run` lần nữa) theo sự đồng ý của người dùng mới khởi động được; các thư mục `.bak-*` còn đó, xóa tay khi không cần.
- Khảo sát tải 32 luồng lặp lại: không lỗi HTTP, DB nhất quán, kết quả cùng mức với lần đầu.

## Phát hiện từ bộ nhãn thay thế AI (2026-12-06)
Theo yêu cầu của người dùng, AI gán nhãn thay thế cho 600 câu nguồn PTIT (`docs/data_cards/gold.md`, mục cuối; kết quả `results/ai_proxy_ptit_eval.json`). Đây **không** phải test vàng và **không** đổi `thresholds.status`; `chosen_on_gold` vẫn chỉ đặt được sau khi người gán nhãn, vì nó mở khóa việc tự gỡ.
- Có rất ít câu độc hại trong mẫu, nên không đủ để chọn hay xác nhận ngưỡng.
- Đáng chú ý cho vận hành: trên nguồn này, tỉ lệ câu lành bị đẩy vào hàng đợi duyệt ở ngưỡng hiện tại cao (xem `clean_at_or_above_low` so với `n_clean` trong file kết quả). Ngưỡng chọn trên ViHOS có thể làm ngập hàng đợi review khi chuyển sang miền khác. Cần gold thật để chọn lại; trong pilot, theo dõi độ dài hàng đợi và cân nhắc nâng ngưỡng thấp tạm thời.

## Đánh giá trên test vàng do người gán (2026-12-07)
Hai người gán 600 câu nguồn PTIT; người dùng chốt các câu bất đồng, chọn ngưỡng trên gold_dev, đặt mức cổng trước khi xem test, rồi chạy gold_test một lần. Số liệu: `results/gold_agreement.json`, `results/tfidf_gold_test.json`, `results/pipeline_gold_test.json`.
- `python scripts/quality_gate.py --require`: **TRƯỢT** ở `min_recall_toxic`. Không chỉnh ngưỡng hay mức cổng sau khi thấy test.
- Kết luận: đủ cho demo và bảo vệ đồ án (kết quả âm được nêu trung thực). Pilot chỉ để thu dữ liệu và có người trực, không dựa vào mô hình để lọc. Production: chưa.
- Mục "Phát hiện từ bộ nhãn thay thế AI" ở trên là bước trước đó, đã được thay bằng số gold.

## Sau đợt vá và PhoBERT (2026-12-07)
- Đợt vá service (Antigravity viết, AI review và sửa): báo cáo cần `reporter_id` và đủ người mới mở lại case, hàng đợi tính trong SQL, tùy chọn bắt buộc token, che dữ liệu quá hạn. Chi tiết: `docs/antigravity_report.md`.
- PhoBERT train lại trên CPU, hiệu chỉnh, chạy trong service; so với TF-IDF trên gold_dev: `results/phobert_gold_dev.json`, `results/pipeline_phobert_gold_dev.json`, `results/threshold_curve_phobert_gold_dev.json`.
- `python tasks.py test` xanh sau khi gộp; demo end-to-end xanh trên service cục bộ với cả TF-IDF và PhoBERT. Demo Docker **chưa** chạy lại (Docker Desktop không khởi động được).
- Kết luận ở đầu tài liệu không đổi: gold quá nhỏ để nói mô hình nào đủ dùng.

## Chuyển sang PhoBERT (2026-12-07)
Người dùng chọn PhoBERT, giữ ngưỡng, rồi gold_test được chạy một lần cho nó (`results/phobert_gold_test.json`, `results/pipeline_phobert_gold_test.json`).
- `python scripts/quality_gate.py --require`: **ĐẠT**, nhưng sát mức tối thiểu; thay đổi một câu là kết quả đảo.
- Không được chỉnh ngưỡng hay mô hình dựa trên gold_test nữa; thay đổi tiếp theo cần test mới.
- Các kết luận ở bảng đầu và mục "Chặn production" không đổi: gold quá nhỏ, không có HATE. Câu "không đạt cổng chất lượng" ở trên nói về TF-IDF.
