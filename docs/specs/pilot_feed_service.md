# Spec: Recommendation Service — Chế độ Live cho Pilot Nội bộ (G1–G5)

Tài liệu thiết kế ngắn cho chế độ `live` của Recommendation Service, tách biệt hoàn toàn với chế độ mô phỏng (`sim`).

## 1. Tách chế độ `sim | live`
- Cấu hình `configs/recommendation.yaml: mode` nhận `"sim"` (mặc định, giữ nguyên 100% hành vi và test hiện có) hoặc `"live"`.
- Biến môi trường `RECOMMENDATION_MODE` ghi đè `mode` trong config; mọi giá trị khác `"sim"` / `"live"` bị từ chối ngay khi khởi động (`ValueError`).
- Chế độ `live` **không** đọc dữ liệu mô phỏng (`data/_synthetic_do_not_report/`) và **không** dùng mô hình train từ dữ liệu mô phỏng. Mọi phản hồi `/health` và `/rank` trả `simulated: false`.

## 2. Lưu trữ SQLite (G1)
- Một file SQLite trong `var/` (`configs/recommendation.yaml: live.db_path`, mặc định `var/newsfeed_live.sqlite`), chế độ `WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA user_version=1`, mọi thao tác ghi chạy trong giao dịch `BEGIN IMMEDIATE`.
- Toàn bộ ID (`user_id`, `post_id`, `event_id`, `request_id`) là chuỗi (`TEXT`) do backend cấp, giới hạn độ dài `<= live.max_id_length` (mặc định 128 ký tự). Thời gian là số nguyên giây Unix (`INTEGER`).
- Các bảng chính:
  - `users(user_id, created_at, updated_at)`
  - `friendships(user_a, user_b, created_at)` — lưu chuẩn hóa `user_a < user_b`
  - `posts(post_id, author_id, topic, created_at, moderation_action, deleted)` — chủ đề thiếu lưu thành hằng `live.unknown_topic` (`"__unknown__"`)
  - `feed_requests(request_id, user_id, ranker_used, created_at, items_json)`
  - `impressions(event_id, request_id, user_id, post_id, position, shown_at)` — idempotent theo `event_id`
  - `events(event_id, request_id, user_id, post_id, type, at)` — `type IN ('click', 'like', 'comment')`, idempotent theo `event_id`

## 3. Feature trực tiếp dùng chung `FeatureState` (G1)
- Mở rộng `src/newsfeed/features.py: FeatureState` để hỗ trợ cả ID kiểu `int` (offline/sim, giữ kết quả trùng từng bit) và ID kiểu `str` (live), bổ sung thêm/xóa bài, thêm/hủy kết bạn và dựng lại trạng thái từ DB khi khởi động lại hoặc sau khi xóa người dùng.
- Endpoint nạp dữ liệu (yêu cầu Bearer token backend):
  - `PUT /users/{user_id}`: tạo/cập nhật người dùng
  - `PUT /friendships` / `DELETE /friendships`: kết bạn / hủy kết bạn
  - `POST /posts`: tạo bài (`post_id`, `author_id`, `topic?`, `created_at`, `moderation_action?`)
  - `PATCH /posts/{post_id}/moderation`: cập nhật hành động kiểm duyệt
  - `DELETE /posts/{post_id}`: xóa bài khỏi ứng viên
  - `POST /impressions`, `POST /impressions/batch` (tối đa `live.max_impression_batch` bản ghi trong một giao dịch, idempotent), `POST /events`: ghi lượt hiển thị và phản ứng (`click`/`like`/`comment`), idempotent theo `event_id`; báo 404/422 rõ ràng nếu user/post không tồn tại.

## 4. Xếp hạng cho người dùng thật (G2) & Log đánh giá (G3)
- `POST /rank` ở chế độ `live`:
  - Ứng viên: bài chưa xóa, trong cửa sổ `live.max_post_age_h`, chưa xem, không phải của chính người dùng, `moderation_action` không thuộc `exclude_actions`. Nếu `live.fail_closed_unmoderated=true` (mặc định), bài có `moderation_action=null` cũng bị loại (fail-closed).
  - Ranker mặc định: `"heuristic"` (đọc `heuristic` từ `configs/newsfeed.yaml`), tự động chuyển sang `"newest"` khi người dùng chưa có tương tác nào (`viewer_impressions == 0` và `viewer_clicks == 0`).
  - `ranker="model"` chỉ được phép khi đã có mô hình train từ log live được promote trong `live.registry_dir`; nếu chưa có thì trả 422 rõ ràng.
  - Phản hồi luôn ghi `simulated: false`, `ranker_used`, `request_id`, `next_cursor` (phân trang ổn định dựa trên danh sách bài đã chốt của `request_id`).
  - `explain=true`: `heuristic` trả đóng góp từng số hạng có trọng số (top 3 theo trị tuyệt đối); `model` trả `pred_contrib` gộp theo `ablation_groups`; `newest`/fallback trả `reasons: []`. Luôn kèm `facts` quan sát được.
  - Giữ nguyên trần đa dạng (`max_per_author`, `max_per_topic` + backfill) và `DEMOTE`.
- Ghi log mỗi lần xếp vào `feed_requests` (cắt tối đa `live.max_feed_log_items` bài, mặc định 200; phân trang dừng tại giới hạn này để tránh phình log); endpoint `GET /stats` (token quản trị) trả thống kê số feed, lượt hiển thị và click theo `ranker_used`.

## 5. Huấn luyện lại từ log live và promote thủ công (G4)
- `scripts/train_live_ranker.py`: dựng bảng feature point-in-time từ SQLite bằng `FeatureState`, chia train/val theo thời gian có vùng đệm `label_window_s`, từ chối (mã 2) khi số phiên / số click / số người dùng dưới ngưỡng trong `configs/recommendation.yaml: live.train`.
- Lưu ứng viên + chỉ số `val` vào `live.registry_dir/candidates/<id>/`; **không** tự đổi mô hình đang dùng và **không** ghi vào `results/`.
- `python tasks.py promote-feed <id> [--yes | --rollback]`: mặc định chỉ in thông tin ứng viên; chỉ khi có `--yes` mới đổi `active.json`.

## 6. An toàn và quyền riêng tư (G5)
- Chế độ `live` bắt buộc có hai Bearer token hợp lệ (`>= 16` ký tự) từ biến môi trường: `RECOMMENDATION_API_TOKEN` (backend) và `RECOMMENDATION_ADMIN_TOKEN` (quản trị). Thiếu hoặc quá ngắn -> từ chối khởi động.
- Bật `BodyLimitMiddleware` và `RateLimiter` (`services/security.py`) mặc định ở chế độ `live` (trả 413 / 429 kèm `Retry-After`). Do một backend mạng xã hội gọi tập trung từ cùng một IP cho mọi người dùng, mặc định đặt cao (`12000` req/phút/IP ≈ 200 req/s và `600` req/phút/người) kết hợp `POST /impressions/batch` để tránh chặn nhầm chính backend.
- `DELETE /users/{user_id}` (token quản trị): xóa toàn bộ dữ liệu liên quan người dùng (bài viết, quan hệ, lượt hiển thị, phản ứng, feed_requests, bản ghi user) trong một giao dịch SQLite (`secure_delete=ON` + `wal_checkpoint(TRUNCATE)`) và dựng lại trạng thái bộ nhớ ngay lập tức.
- Lỗi không lộ stack trace, token hay dữ liệu của người dùng khác; log không ghi token.
