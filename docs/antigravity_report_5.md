# Báo cáo đợt 5 (Antigravity) — Ghép hệ thống, Pilot E2E, Tích hợp & PhoBERT Feedback (H1–H3, K1 + Review 5)

- Nhánh: `antigravity/batch-5` (tách từ `fdfe87a`).
- Phạm vi: chỉ thay đổi trong thư mục dự án; không sửa/xóa `results/`, `data/`, `models/`, không chạm `configs/{thresholds,quality,rules}.yaml`, `placeholder_cap.allow_auto_remove`, các mục đóng băng trong `configs/newsfeed.yaml`, hay `scorer.kind` mặc định.

## 1. Các mục đợt 5 đã làm và commit tương ứng

1. **`ef87fa5` — H1: Bộ ghép `services/gateway/` với outbox SQLite bền và đồng bộ `/changes`**
   - Bổ sung endpoint chỉ đọc `GET /changes` (yêu cầu `MODERATOR_TOKEN`) trong `services/moderation/{store,service,app}.py` trả `final_action` hiệu lực sau duyệt tay, kháng nghị và rescore (không đổi hành vi moderation hiện có).
   - Tạo `services/gateway/{__init__.py, outbox.py, service.py, app.py}`: nhận bài mới/bản sửa qua `POST /posts`, kiểm duyệt qua `/moderate` trước khi tạo/cập nhật bài bên Live Feed (tuyệt đối không gửi/lưu nội dung chữ sang Feed), đồng bộ thay đổi từ `/changes` qua outbox SQLite WAL bền trong `var/gateway.sqlite`.
2. **`40d451c` — H2: `python tasks.py pilot` và `scripts/pilot_e2e.py`**
   - Thêm `python tasks.py pilot` chạy đồng thời 3 service (moderation, live feed, gateway) chỉ trên `127.0.0.1`, lấy token từ biến môi trường hoặc tự sinh ngẫu nhiên cho phiên chạy và chỉ in ra màn hình (không ghi file).
   - Thêm `scripts/pilot_e2e.py` tự khởi chạy 3 service với DB tạm và `MODERATION_SCORER_KIND=tfidf` (không cần PhoBERT/Docker), kiểm tra luồng đầu-cuối từ tạo người dùng, đăng bài sạch/vi phạm, duyệt tay, kháng nghị, xem feed, ghi hiển thị/click tới `GET /stats`.
3. **`7896db4` — H3: Tài liệu tích hợp `docs/INTEGRATION.md`, cập nhật `README.md` và `docs/OPERATIONS.md`**
   - Viết `docs/INTEGRATION.md` (tiếng Việt) kèm sơ đồ luồng mermaid, thứ tự gọi, danh sách mọi endpoint của cả 3 service, mã lỗi & cách thử lại, token, giới hạn, xóa dữ liệu người dùng và sao lưu SQLite WAL.
   - Có test tự động đối chiếu mọi route của cả 3 FastAPI app đều có mặt trong `docs/INTEGRATION.md`.
4. **`093a0f3` — K1: Đưa nhãn phản hồi / nhãn tay vào `src/moderation/train_phobert.py`**
   - Thêm cờ tường minh `--feedback`, `--output-dir`, `--demo` vào `src/moderation/train_phobert.py`; tái sử dụng `load_feedback`, `forbidden_keys(gold_files())`, `merge_training` và `assert_no_leakage` (chỉ gộp vào `train`, tuyệt đối chặn `gold_dev`/`gold_test` và câu trùng/gần trùng).
   - Từ chối ghi đè `models/phobert_vihos`, lưu sang thư mục riêng kèm `manifest.json` (`weights_sha256`, `expected_sha256_prefix`, `auto_activated: false`, hướng dẫn hiệu chỉnh và đổi cấu hình thủ công).

## 2. Sửa đủ 9 mục sau review (`ANTIGRAVITY_REVIEW_5.md`)

1. **`348d2db` — Lỗi #1–#4 (Gateway outbox):**
   - **#1 Bản cũ không ghi đè bản mới:** kiểm tra `content_version < latest_version` trước khi chạy mọi việc (`submit_post`, `sync_action`), đánh dấu `superseded` + xóa văn bản tạm; `POST /posts` với version cũ hơn trả `409`.
   - **#2 Ẩn bài bền khi sửa:** ghi cờ `needs_hide=True` trong cùng giao dịch outbox khi `content_version > 1`; mọi lần thử lại đều `PATCH moderation_action=null` sang Feed trước khi gọi moderation.
   - **#3 Không mất quyết định mới nhất khi Feed tạm tắt:** so sánh với `desired_action` mới nhất (kể cả việc đang chờ) và chỉ giữ 1 việc `sync_action` đang chờ cho mỗi bài để outbox không phình.
   - **#4 Lỗi vĩnh viễn không làm kẹt:** lấy việc trực tiếp theo `id` (`get_job`); lỗi 4xx vĩnh viễn (trừ 408/429) đánh dấu `failed`, xóa sạch văn bản tạm, đếm trong `/health.failed_outbox` và trả đúng mã 4xx về backend khi đăng bài (không trả 202); `404` khi `sync_action` thì kết thúc gọn; lỗi tạm có backoff (`next_attempt_at`).
2. **`4992ef6` & `080c23b` — Lỗi #5 & #6:**
   - **#5 Xóa bài / xóa tác giả qua Gateway:** thêm `DELETE /posts/{post_id}` và `DELETE /authors/{author_id}` hủy việc chờ, xóa sạch văn bản tạm trong `gateway.sqlite`, đánh dấu `deleted=1` (chặn tạo lại với 409) và xóa bền bên Feed qua outbox.
   - **#6 Đường dẫn tương đối trong `train_phobert.py`:** `meta["checkpoint_dir"]` lưu dạng tương đối với `ROOT` khi nằm trong repo, tránh lộ đường dẫn máy cục bộ vào `results/*.json`.
3. **`fbb0f59` — Lỗi #7 (`scripts/pilot_e2e.py`):** bổ sung kiểm tra chiều gỡ bài sạch (đủ báo cáo mở lại case -> moderator `REMOVE` -> bài biến mất khỏi feed) và sửa bài sạch sang bản vi phạm v2 -> bài bị ẩn khỏi feed.
4. **`b701d35` — Lỗi #8 (`docs/INTEGRATION.md`):** bổ sung ví dụ request **và** response cho mọi route moderation backend dùng, phản hồi 202/409 và `DELETE /posts`, `DELETE /authors` của gateway; thêm test tự động đối chiếu toàn bộ 13 JSON request mẫu với model Pydantic thật.
5. **`13ba059` — Lỗi #9 (`docs/READINESS.md`):** cập nhật các dòng đã cũ về gold, rule HATE đã duyệt, rate limit, chế độ live newsfeed, gateway và PhoBERT theo đúng mã hiện tại và `results/` (không tự gõ số mới).
6. **`4cd5e2f` — Vá thêm race condition phát hiện khi chạy full test:** giữ `self._lock` xuyên suốt `upsert_post_and_enqueue` + `_execute_job` trong `GatewayService.submit_post` để worker nền không chiếm mất việc trước khi trả `moderation_action`/`case_id`, và để `flush()` tường minh bỏ qua backoff trong khi `run_forever()` tôn trọng backoff.

## 3. Kết quả kiểm thử

- `python tasks.py lint`: đạt (mã thoát 0).
- `python scripts/pilot_e2e.py`: đạt (`PILOT E2E OK`, mã thoát 0).
- `python tasks.py test`: **1278 passed, 4 skipped** (bao gồm 11 test mới trong `tests/test_batch5.py`).

## 4. Những gì chưa kiểm

- Chưa chạy huấn luyện PhoBERT thật với `--feedback` trên tập ViHOS đầy đủ (theo đúng yêu cầu K1: chỉ test bằng mô hình PyTorch tí hon trong `tmp_path`).
- Chưa chạy `python tasks.py pilot` tương tác thủ công dài hạn dưới tải đồng thời từ ứng dụng web/app thật (đã kiểm chứng tự động qua `scripts/pilot_e2e.py` với 3 tiến trình uvicorn thật và bộ test trong `tests/test_batch5.py`).

## 5. Sửa tiếp sau Review 6 (`ANTIGRAVITY_REVIEW_6.md`)

- **`2b173ea` — Hai lỗi an toàn fail-closed của gateway outbox:**
  1. **Giới hạn backoff cho việc hạn chế nội dung:** các việc ẩn bài khi sửa (`needs_hide=True`), đồng bộ `REMOVE`/`REVIEW`/`DEMOTE`, `delete_post` và `delete_author` chỉ backoff tối đa `2.0s` (một nhịp worker), tránh để bản cũ hiện thêm tới 60 giây khi Feed sống lại; backoff dài (tối đa 60s) chỉ áp dụng cho việc không hạn chế.
  2. **Thử lại `401`/`403` thay vì bỏ vĩnh viễn:** tách `401`/`403` khỏi `_is_permanent_4xx` vì đây là lỗi cấu hình token có thể khắc phục; ghi cảnh báo rõ trong log (không lộ token), giữ việc ở trạng thái `pending` và bổ sung `retrying_outbox` vào `GET /health` (cập nhật `docs/INTEGRATION.md`).
- **Kiểm chứng sau Review 6:** `python tasks.py lint` đạt (mã 0); `python scripts/pilot_e2e.py` đạt (`PILOT E2E OK`, mã 0); `python tasks.py test` đạt **1280 passed, 4 skipped** (13 test trong `tests/test_batch5.py`).

