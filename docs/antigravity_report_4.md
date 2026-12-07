# Báo cáo đợt 4 (Antigravity) — Chế độ Live cho Recommendation Service (G1–G5)

- Nhánh: `antigravity/batch-4` (tách từ `f127b7a`).
- Phạm vi: chỉ thay đổi trong thư mục dự án; không sửa/xóa `results/`, `data/`, `models/`, không chạm các mục đóng băng của `configs/newsfeed.yaml`, không chạm `configs/{thresholds,quality,rules}.yaml` hay mã kiểm duyệt.

## 1. Các mục đã làm và commit tương ứng

1. **`5d421cd` — Spec `docs/specs/pilot_feed_service.md`**
   - Thiết kế ngắn cho chế độ `mode: sim | live`, schema SQLite có version, dùng chung `FeatureState`, xếp hạng người dùng thật (G2), log đánh giá (G3), huấn luyện lại + promote thủ công (G4) và an toàn/xóa dữ liệu người dùng (G5).

2. **`ee3c08e` — G1: Chế độ `live`, SQLite store, mở rộng `FeatureState`, API nạp dữ liệu**
   - Thêm `mode: sim` và mục `live:` vào `configs/recommendation.yaml` (ghi đè bằng `RECOMMENDATION_MODE`; từ chối giá trị lạ qua `resolve_mode` trong `services/recommendation/factory.py`). Chế độ `sim` mặc định giữ nguyên 100% hành vi và test cũ; chế độ `live` không đọc dữ liệu mô phỏng và trả `simulated: false`.
   - Mở rộng `src/newsfeed/features.py: FeatureState` hỗ trợ khởi tạo rỗng, ID chuỗi, thêm/xóa bài, thêm/hủy kết bạn; giữ nguyên bảng feature offline trùng từng bit.
   - Tạo `services/recommendation/live_store.py` (SQLite WAL, `PRAGMA user_version=1`, `PRAGMA foreign_keys=ON`, giao dịch `BEGIN IMMEDIATE`) với các bảng `users`, `friendships`, `posts`, `feed_requests`, `impressions`, `events`, idempotent theo `event_id`.
   - Tạo `services/recommendation/live_service.py` (`LiveRecommendationService`), `src/newsfeed/live_registry.py` và `create_live_app` trong `services/recommendation/app.py` với đầy đủ endpoint nạp dữ liệu (`PUT /users/{user_id}`, `PUT/DELETE /friendships`, `POST /posts`, `PATCH /posts/{post_id}/moderation`, `DELETE /posts/{post_id}`, `POST /impressions`, `POST /events`), chủ đề thiếu dùng `live.unknown_topic` (`"__unknown__"`), khởi động lại dựng lại trạng thái từ DB cho cùng kết quả.

3. **`ef048f6` — G2 & G3: Xếp hạng người dùng thật, phân trang ổn định, log và thống kê**
   - Mặc định `ranker="heuristic"` (đọc `configs/newsfeed.yaml: heuristic.weights`), tự chuyển sang `"newest"` khi người dùng chưa có tương tác nào; `"model"` chỉ dùng được khi đã có mô hình live được promote (chưa có thì trả 422).
   - Ứng viên lọc trong cửa sổ `live.max_post_age_h`, chưa xem, không phải của mình, không bị xóa, không thuộc `exclude_actions`, và fail-closed loại bài có `moderation_action=null` khi `fail_closed_unmoderated=true`.
   - Phản hồi ghi `simulated: false`, `ranker_used`, `request_id`, `next_cursor` (phân trang ổn định dựa trên danh sách đã chốt trong `feed_requests`); `explain=true` trung thực (heuristic trả top-3 đóng góp từng số hạng, model trả `pred_contrib` theo nhóm, newest/fallback trả `[]`); giữ nguyên trần đa dạng và `DEMOTE`.
   - Endpoint `GET /stats` (token quản trị) thống kê số feed, lượt hiển thị và click theo `ranker_used`.

4. **`96a6a30` — G4: Huấn luyện từ log live và promote thủ công**
   - Thêm `scripts/train_live_ranker.py`: dựng bảng feature point-in-time từ SQLite bằng `FeatureState`, chia train/val theo thời gian kèm vùng đệm `label_window_s`, từ chối (mã 2) khi dưới ngưỡng (`min_sessions`, `min_clicks`, `min_users`), lưu ứng viên + chỉ số `val` vào `live.registry_dir/candidates/<id>/`, không tự kích hoạt và không ghi vào `results/`.
   - Thêm `scripts/promote_feed.py` và lệnh `python tasks.py promote-feed <id> [--yes | --rollback]` trong `tasks.py` (mặc định chỉ in thông tin, chỉ đổi `active.json` khi có `--yes`).

5. **`711eb80` — G5: An toàn, giới hạn body/tần suất, xóa dữ liệu người dùng**
   - Chế độ `live` bắt buộc cả `RECOMMENDATION_API_TOKEN` và `RECOMMENDATION_ADMIN_TOKEN` (`>= 16` ký tự theo `services/security.py`), tách quyền API vs quản trị (401 khi thiếu hoặc sai vai trò).
   - Bật mặc định `BodyLimitMiddleware` (413) và `RateLimiter` (429 kèm `Retry-After`).
   - `DELETE /users/{user_id}` (token quản trị) xóa người, bài, quan hệ, lượt hiển thị, phản ứng và `feed_requests` trong một giao dịch SQLite (`secure_delete=ON` + `wal_checkpoint(TRUNCATE)`) và dựng lại ngay bộ đếm trong bộ nhớ.
   - Lỗi không lộ stack trace hay chi tiết nội bộ; log không ghi token.

## 2. Kết quả kiểm thử

- `python tasks.py lint`: đạt (mã thoát 0).
- `python tasks.py test`: **1259 passed, 4 skipped** (bao gồm 8 test mới bao phủ G1–G5 trong `tests/test_batch4.py`).

## 3. Những gì chưa kiểm

- Chưa chạy tiến trình uvicorn thật ở chế độ `RECOMMENDATION_MODE=live` với traffic đồng thời từ mạng xã hội thật (đã kiểm chứng đầy đủ qua `FastAPI TestClient`, SQLite thật trên `tmp_path`, `train_live_ranker.py` và `promote_feed.py`).
- Chưa đo hiệu năng/độ trễ khi quy mô DB live lên hàng chục nghìn bài viết (chưa có dữ liệu pilot thật).

## 4. Sau review (`ANTIGRAVITY_REVIEW_4.md`)

Đã sửa đủ 7 lỗi (mỗi lỗi có test đỏ trước và commit riêng):

1. **`94fac0f` — Sửa phân trang lặp bài khi có bài bị gỡ giữa các trang:** nhánh cursor trong `LiveRecommendationService.rank` giữ nguyên chỉ số gốc trong `saved["items"]` nên `next_cursor` luôn trỏ ngay sau bài cuối đã trả, không lặp và không sót.
2. **`61a865e` — Promote mô hình live có hiệu lực mặc định:** khi không gửi `ranker`, có mô hình live đã promote và người dùng có lịch sử thì dùng `model` (vẫn `newest` với cold-start và vẫn `heuristic` khi gọi rõ `ranker="heuristic"`); `/health.default_ranker` phản ánh đúng.
3. **`9fc7d74` — Nâng giới hạn tần suất cho backend tập trung và thêm `POST /impressions/batch`:** nâng mặc định lên `12000` req/phút/IP và `600` req/phút/người (ghi rõ lý do trong `configs/recommendation.yaml` và `docs/specs/pilot_feed_service.md`), bổ sung `POST /impressions/batch` (tối đa `live.max_impression_batch=100`, idempotent, một giao dịch nguyên tử).
4. **`29a8236` — Mô hình đã promote bị hỏng/thiếu không làm sập khởi động:** `load_active_model` ghi log lỗi, trả về `(None, bid, error)` để service chạy `heuristic`, đồng thời `/health` báo `model: "error"` kèm `model_error`.
5. **`6807ef7` — Khóa bao trọn ghi DB và cập nhật bộ nhớ:** đưa toàn bộ mutator, `rebuild_from_store` và `delete_user` vào cùng một `self._lock`; test đa luồng ghi xen `delete_user` khớp 100% với bản dựng lại từ SQLite.
6. **`d1f24c5` — Dùng chung `src.newsfeed.baselines.TERMS` và `validate_heuristic`:** xóa công thức heuristic chép lại trong `LiveRecommendationService`, gọi `validate_heuristic` khi khởi tạo.
7. **`5d67ad9` — Giới hạn độ dài `feed_requests` lưu trữ:** thêm `live.max_feed_log_items: 200` trong `configs/recommendation.yaml` (và spec); `feed_requests` và phân trang dừng tại giới hạn này.

**Kiểm chứng sau review:** `python tasks.py lint` đạt (mã 0); `python tasks.py test` đạt **1266 passed, 4 skipped** (15 test trong `tests/test_batch4.py`).

