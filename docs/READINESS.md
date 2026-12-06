# Đánh giá mức sẵn sàng chạy thực tế (rà soát 2026-12-06)

Tự rà soát bởi AI, theo từng mốc. Không có con số đo mới gõ tay ở đây; số liệu nằm ở `results/` (quy tắc 1 của CLAUDE.md).

## Kết luận
| Mục đích | Kết luận |
|---|---|
| Demo, bảo vệ đồ án, chạy trên máy cá nhân | **Sẵn sàng** |
| Pilot nội bộ, lưu lượng thấp, có moderator người xem mọi quyết định gỡ | **Sẵn sàng có điều kiện** (mục "Điều kiện cho pilot") |
| Production công khai, nội dung người dùng thật | **Chưa sẵn sàng** (mục "Chặn production") |

## Rà soát theo mốc
| Mốc | Trạng thái | Nhận xét |
|---|---|---|
| Sprint 1: dữ liệu, baseline | Xong | Chỉ đo trên ViHOS; chống rò rỉ có test. Hạn chế: một nguồn, domain shift chưa đo được vì chưa có gold. |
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
2. Giữ `thresholds.status` khác `chosen_on_gold` cho đến khi có gold: service sẽ không tự gỡ, mọi gỡ đều qua người duyệt.
3. Người duyệt `docs/community_standards.md` và `configs/rules.yaml` trước khi nhận nội dung thật.
4. Quyết định chính sách lưu trữ/xóa văn bản người dùng (DB đang giữ nguyên văn; xem `docs/OPERATIONS.md`).
5. Có người trực xem `/health` và hàng đợi review.

## Chặn production
- Chưa có test vàng và ngưỡng chọn trên gold; chưa biết độ chính xác trên nguồn ngoài ViHOS.
- Rule và tiêu chuẩn cộng đồng chưa được người duyệt.
- Newsfeed chỉ kiểm chứng trên dữ liệu mô phỏng.
- Không xác thực người dùng cuối, không rate limit, không xóa/hết hạn dữ liệu, một tiến trình + SQLite.
- PhoBERT chưa được kiểm tra trong service với trọng số thật; ảnh Docker không có torch. TF-IDF là mô hình duy nhất đã chạy trong service.
- CI chưa từng chạy trên GitHub (repo chưa có remote).

## Việc chỉ người làm được
Gán nhãn gold (hai người, `docs/gold_workflow.md`), duyệt rule và tiêu chuẩn, chọn ngưỡng cuối trên gold_dev, đặt mức cổng chất lượng, đọc và sửa báo cáo nháp, quay video demo, đưa repo lên remote riêng, tùy chọn tải trọng số PhoBERT và chạy nhiều seed trên Colab.

## Đánh giá lại sau khi vá (2026-12-06)
- `python tasks.py test`: toàn bộ xanh sau các sửa.
- Demo end-to-end (`scripts/demo_e2e.py`) chạy xanh trên service cục bộ có bật cả hai token; gọi `/moderate` không token nhận 401.
- Demo trong Docker: build lại ảnh, `docker compose up --wait` healthy, `scripts/demo_e2e.py` xanh với cả hai token, `/health` báo `backend_auth: true`, `/moderate` không token nhận 401. Docker Desktop phải đổi tên ba thư mục socket cũ (`run`, `docker-secrets-engine`, rồi `run` lần nữa) theo sự đồng ý của người dùng mới khởi động được; các thư mục `.bak-*` còn đó, xóa tay khi không cần.
- Khảo sát tải 32 luồng lặp lại: không lỗi HTTP, DB nhất quán, kết quả cùng mức với lần đầu.

## Phát hiện từ bộ nhãn thay thế AI (2026-12-06)
Theo yêu cầu của người dùng, AI gán nhãn thay thế cho 600 câu nguồn PTIT (`docs/data_cards/gold.md`, mục cuối; kết quả `results/ai_proxy_ptit_eval.json`). Đây **không** phải test vàng và **không** đổi `thresholds.status`; `chosen_on_gold` vẫn chỉ đặt được sau khi người gán nhãn, vì nó mở khóa việc tự gỡ.
- Có rất ít câu độc hại trong mẫu, nên không đủ để chọn hay xác nhận ngưỡng.
- Đáng chú ý cho vận hành: trên nguồn này, tỉ lệ câu lành bị đẩy vào hàng đợi duyệt ở ngưỡng hiện tại cao (xem `clean_at_or_above_low` so với `n_clean` trong file kết quả). Ngưỡng chọn trên ViHOS có thể làm ngập hàng đợi review khi chuyển sang miền khác. Cần gold thật để chọn lại; trong pilot, theo dõi độ dài hàng đợi và cân nhắc nâng ngưỡng thấp tạm thời.
