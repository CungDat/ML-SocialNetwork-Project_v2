# Báo cáo đợt 1: vá service + dọn mã (Antigravity)

Nhánh `antigravity/production-hardening`. Mỗi mục một commit, test đỏ viết trước. Test của cả đợt nằm ở
`tests/test_production_hardening.py`; test cũ chỉ được sửa ở chỗ gọi API đã đổi chữ ký (nêu ở từng mục).
Không có số đo nào được gõ tay vào tài liệu này.

Kiểm toàn bộ: `python tasks.py test` (và `python tasks.py lint`).

## 1. Báo cáo có người báo cáo (`d278a00`)
- **Làm gì:** `POST /cases/{id}/report` nhận `reporter_id` + `reason` qua schema riêng `ReportIn` (không dùng chung `AppealIn`).
  Bảng `user_reports` có `reporter_id` và `UNIQUE(case_id, reporter_id)`; báo cáo trùng trả 409 (`DuplicateReport`).
  Case `closed` chỉ mở lại khi đủ `reports.reopen_threshold` người báo cáo độc lập; mỗi báo cáo cộng
  `queue.report_weight` vào priority.
- **File:** `configs/service.yaml`, `services/moderation/{app,service,store}.py`.
- **Migration:** schema v4 → v5 (`MIGRATIONS[4]` thêm cột `reporter_id`, giữ sao lưu). Báo cáo cũ có `reporter_id = NULL`
  vẫn nâng cấp được và vẫn được đếm trong thống kê. Bước 3 → 4 nay tự tạo bảng `user_reports` thay vì để `SCHEMA` tạo.
- **Đổi hành vi có chủ ý:** báo cáo đầu tiên không còn mở lại case `closed` ngay (trước đây mở ngay). Mặc định
  `reopen_threshold: 3`, `report_weight: 0.25` là **bản nháp, cần người duyệt**. Test cũ `test_week6`, `test_hardening`
  chỉ sửa lời gọi cho đúng chữ ký mới, không nới điều kiện.
- **Lưu ý:** một người bị ràng buộc `UNIQUE` chỉ tính theo chuỗi `reporter_id` do backend gửi; service không xác thực danh tính này.

## 2. Truy vấn (`180178d`)
- **Làm gì:** index `moderation_cases(status)` và `jobs(status, next_attempt_at)`. Priority, `ORDER BY ... LIMIT ? OFFSET ?` chạy
  trong SQL (`Store.queue_page`), `total` đếm bằng SQL. `case_texts()` dùng `WHERE id IN (...)`, chia lô 900 tham số.
- **Tương đương:** `test_sql_queue_matches_python_reference_and_paginates_in_sql` so với đúng công thức Python cũ trên dữ liệu có
  p thiếu, p dưới sàn, hòa điểm, case tương lai (tuổi kẹp 0), case có báo cáo, case chấm lại; kết quả giống hệt (sai số float 1e-14).
- **File:** `services/moderation/{store,service}.py`. `Store.open_cases()` không còn ai gọi nên đã bị thay (không phải xoá riêng).

## 3. Pool chấm điểm (`7f2e632`)
- **Làm gì:** `_call_scorer` dùng một `ThreadPoolExecutor(max_workers=max_inflight)` tạo một lần. Giữ nguyên timeout,
  nhả `_slots`, circuit breaker. `ModerationService.close()` được gọi từ lifespan của app.
- **Điểm cần review kỹ:** luồng của `ThreadPoolExecutor` mặc định không phải daemon và bị `atexit` join, nên scorer treo sẽ chặn
  tắt tiến trình (đã tái hiện bằng thực nghiệm). Mã khởi tạo trước các luồng từ một luồng daemon rồi gỡ chúng khỏi
  `concurrent.futures.thread._threads_queues`. **Đây dùng một chi tiết nội bộ (private) của thư viện chuẩn**; có thể vỡ ở phiên bản Python khác.
  Test `test_hung_scorer_never_blocks_service_or_process_shutdown` chạy tiến trình con với scorer treo vĩnh viễn và yêu cầu thoát sạch.
- **File:** `services/moderation/{service,app}.py`.

## 4. PhoBERT scorer (`8b4c320`)
- **Làm gì:** `padding="max_length"` → `padding=True` chỉ trong `PhoBertScorer.score`. Mã huấn luyện (`train_phobert.py`) không đổi.
- **Kiểm:** test dùng mô hình BERT tí hon tạo tại chỗ, kiểm độ dài đầu vào đúng độ dài thật và điểm khớp bản `max_length` (sai số 1e-6).
- **Chưa kiểm:** trọng số PhoBERT thật (không tải).

## 5. Fail-closed (`7369830`)
- **Làm gì:** `auth.require_tokens` (mặc định `false`) hoặc biến môi trường `MODERATION_REQUIRE_TOKENS`: thiếu/ngắn
  `MODERATOR_TOKEN` hoặc `BACKEND_TOKEN` thì `create_default_app()` ném `RuntimeError`. Giá trị biến sai chính tả cũng từ chối.
  Thông báo lỗi không chứa giá trị token. Mặc định giữ hành vi demo.
- **File:** `configs/service.yaml`, `services/moderation/{app,service}.py`, `docker-compose.yml`, `docs/OPERATIONS.md`.
- **Giới hạn:** chỉ áp cho `create_default_app` / `create_app(require_tokens=...)`; `create_app` gọi trực tiếp không tham số vẫn theo cấu hình.

## 6. Che dữ liệu cá nhân (commit mới nhất của nhóm)
- **Làm gì:** `python tasks.py redact [--dry-run] [--enable] [--days N] [--db PATH]` (`scripts/redact_pii.py`,
  `Store.redact_closed_cases`). Case `closed`/`resolved`, không có kháng nghị đang mở, mốc đóng cuối quá N ngày: `text` → `[REDACTED]`,
  ghi `redacted_at`. Giữ `text_sha256`, `decisions`, `reviews`. Mặc định tắt (`retention.enabled: false`, từ chối nếu thiếu `--enable`).
  `--dry-run` chỉ đếm. Chạy lại không ghi đè `redacted_at`.
- **Migration:** schema v5 → v6 (`redacted_at`), có sao lưu.
- **Hệ quả đã xử lý:** idempotency theo `text_sha256` vẫn đúng; `/export/labels` bỏ case đã che để `[REDACTED]` không lọt vào tập train.
  Case đã che không còn xuất hiện trong `/export/sample` đúng nghĩa (văn bản là `[REDACTED]`): **người gán nhãn prevalence cần lưu ý**.
- **Chưa làm (cần quyết định chính sách):** `reason` của báo cáo/kháng nghị, `strikes`, `rulesets` vẫn giữ nguyên; `reason` do người dùng gõ có thể chứa dữ liệu cá nhân.
  `redact_after_days: 90` là **bản nháp**.

## 7. Dọn mã chết
- **Cách quét:** (a) file `.py` không được import/gọi/dẫn tới đâu; (b) hàm/lớp/phương thức cấp module trong `src`, `services`, `scripts`,
  `tasks.py` mà tên chỉ xuất hiện ở chỗ định nghĩa và không ở file mã nào khác; (c) import thừa (AST).
- **Kết quả:**
  - (a) Chỉ các file `tests/test_*.py` (pytest tự thu thập) không có tham chiếu: không phải mã chết.
  - (b) Duy nhất `Store.list_jobs` không có tham chiếu ở mã nguồn, nhưng được ba test dùng: **giữ**.
  - (c) Duy nhất `scripts/calibrate.py` import `TfidfLR` cho `joblib.load` (có `noqa`, chủ ý): **giữ**.
- **Kết luận:** không có mã chết nào đủ bằng chứng để xoá, nên **không có commit xoá riêng**. Ngoài phạm vi quét tự động, các script
  một-lần (`make_train_batch.py`, `export_train_batch.py`, `eval_ai_proxy.py`, `prepare_gold_source.py`) chỉ được tài liệu/lệnh tay dẫn tới;
  không xoá vì không đủ bằng chứng là không dùng (đọc trước khi quyết định).

## Bỏ qua và vì sao
- Theo mục "KHÔNG làm": PostgreSQL, Redis, Kafka, webhook, JWT/OIDC, ONNX, ViSoBERT, OCR/ảnh, newsfeed, chuẩn hóa trước mô hình. Không đụng tới.
- Không sửa `results/`, `data/`, `configs/{thresholds,quality,rules}.yaml`, `placeholder_cap.allow_auto_remove`, `docs/community_standards.md`.
- Không `git push`, không gộp `main`, không `git add -A`, không `promote --yes`.

## Ý kiến cho đợt sau (không làm ở đợt này)
- Rate limit và xác thực người dùng cuối vẫn thiếu; `reporter_id` hiện là chuỗi do backend khai.
- Nếu chuyển DB sang máy chủ riêng, `Store.queue_page` (SQL thuần SQLite, dùng CTE) cần xem lại cú pháp.
- Thay cách gỡ `_threads_queues` (private) bằng executor tự viết nếu muốn bỏ phụ thuộc chi tiết nội bộ.

## Sau review (Claude sửa, vì Antigravity hết token)
- **Mục 3 đã hoàn tác:** pool dựa vào chi tiết nội bộ của Python và test tắt service của nó không qua khi chạy lại. Mục 3 ở trên không còn áp dụng.
- Điểm ưu tiên theo báo cáo có trần `queue.report_cap`; `reopen_threshold` của `Store.add_report` là bắt buộc; còn một khai báo UNIQUE.
- Case đã che không mở lại bởi báo cáo và không vào mẫu prevalence; lý do báo cáo/kháng nghị cũng được che; bật `secure_delete` và cắt WAL.
- Khi bắt buộc token: từ chối nếu token moderator trùng token backend.
- Test: `tests/test_review_fixes.py`.
