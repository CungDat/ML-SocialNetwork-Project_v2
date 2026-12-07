# Vận hành moderation và recommendation service

Dành cho người chạy thử nội bộ hoặc pilot. Không phải hướng dẫn cho môi trường production công khai (xem `docs/READINESS.md`).

## Biến môi trường
| Biến | Tác dụng | Khi thiếu |
|---|---|---|
| `MODERATOR_TOKEN` (>= 16 ký tự) | Bearer cho endpoint moderator: `/queue`, `/cases/{id}`, `/review`, `/appeals`, `/export/*`, `/jobs/requeue`, `/authors/*` | Các endpoint đó trả 503 (bị tắt) |
| `BACKEND_TOKEN` (>= 16 ký tự, tùy chọn) | Bearer cho endpoint của backend: `/moderate`, `/events`, kháng nghị, báo cáo | Các endpoint đó mở, `/health` báo `backend_auth: false` |
| `MODERATION_REQUIRE_TOKENS` (`1`/`true`, tùy chọn) | Bật chế độ fail-closed (hoặc đặt `auth.require_tokens: true` trong `configs/service.yaml`): từ chối khởi động nếu thiếu/ngắn `MODERATOR_TOKEN` hoặc `BACKEND_TOKEN` | Giữ hành vi demo mặc định |

Hai token khác nhau; token này không mở được endpoint của token kia. Token ngắn hơn mức tối thiểu bị bỏ qua kèm cảnh báo trong log. `/health` và `/metrics` không cần token; không công bố ra Internet.

## Giới hạn đầu vào
- Body tối đa `limits.max_body_bytes` (`configs/service.yaml`, mặc định 32768; service gợi ý 262144 trong `configs/recommendation.yaml`): vượt thì trả 413 trước khi đọc hết body, kể cả gửi theo từng khúc.
- Độ dài văn bản, `content_id`, `author_id`: cùng mục `limits`; vượt thì 422.
- Giới hạn tần suất (`configs/service.yaml: rate_limit`, mặc định tắt): áp cho `/moderate`, `/events`, `/cases/{id}/report`, `/cases/{id}/appeal` theo IP và theo `author_id`/`reporter_id` (khi có); vượt ngưỡng trả 429 kèm `Retry-After`; bộ nhớ bị chặn theo `max_keys`. **Giới hạn:** chỉ có tác dụng trong một tiến trình; khi đặt sau reverse proxy thì IP nhìn thấy là của proxy (nên đặt giới hạn IP ở reverse proxy/API gateway nếu mở rộng ra ngoài mạng tin cậy).

## Cơ sở dữ liệu
- SQLite, một file (mặc định trong `var/`, Docker: volume `moderation-db`). Chứa **văn bản người dùng**: bảo vệ như dữ liệu cá nhân, sao lưu có mã hóa.
- Bảng `decisions`, `reviews`, `strikes`, `appeals` chỉ thêm (trigger chặn sửa/xóa). Lệnh che văn bản cá nhân cho case đã đóng quá hạn lưu trữ (`configs/service.yaml: retention`, mặc định tắt): `python tasks.py redact --dry-run` (xem trước) hoặc `python tasks.py redact --enable --days 90` (thay `text` bằng `[REDACTED]`, ghi `redacted_at`, giữ nguyên `text_sha256` và nhật ký `decisions`/`reviews`; lý do báo cáo và kháng nghị cũng được che). **Các file `.bak-v*` và mọi bản sao lưu vẫn chứa nội dung cũ: phải xóa theo cùng thời hạn.** Lý do do moderator viết trong `reviews` không được che.
- **API đổi không tương thích ngược:** `POST /cases/{id}/report` cần `reporter_id` và `reason`; một người chỉ báo một lần mỗi case (409), case đã đóng mở lại khi đủ `reports.reopen_threshold` người.
- **Nâng schema:** khi mở DB cũ (v2, v3), service sao lưu thành `<file>.bak-v<phiên bản>-<thời điểm>` rồi nâng từng bậc trong một giao dịch; lỗi thì hoàn tác. DB v0/v1 hoặc mới hơn bản mã bị từ chối, không đụng tới. Sau khi nâng, giữ bản sao lưu đến khi kiểm tra xong, rồi xóa tay.
- Sao lưu định kỳ: dừng service hoặc dùng `sqlite3 <db> ".backup <đích>"` (an toàn với WAL).

## Mô hình và ngưỡng
- `configs/thresholds.yaml` có `status`. Chỉ `chosen_on_gold` mới cho service tự gỡ (REMOVE); trạng thái khác thì REMOVE bị hạ xuống REVIEW (`override_reason: thresholds_not_from_gold`). **Không đổi tay `status`.**
- Đổi mô hình đang dùng là việc của người dùng: `python tasks.py promote <id>` / `promote --rollback`. Không chạy `--yes` tự động.
- Thiếu mô hình: service chạy chế độ rule-only, `/health` báo `model: degraded`; worker chấm lại khi mô hình trở lại.

## Giám sát
- `/health`: trạng thái, breaker, số job, `thresholds_status`, `backend_auth`.
- `/metrics` (Prometheus): đếm quyết định, độ trễ, job, breaker. Cảnh báo nên đặt cho: `model: degraded` kéo dài, job dead-letter tăng, hàng đợi review tăng liên tục, tỉ lệ `degraded` > 0 kéo dài.
- Độ trễ và khả năng chịu tải đo thật: `results/latency_service_*.json`; khảo sát tải đồng thời xem `docs/READINESS.md`.

## Chạy
```powershell
$env:MODERATOR_TOKEN = [guid]::NewGuid().ToString('N')
$env:BACKEND_TOKEN = [guid]::NewGuid().ToString('N')
python tasks.py serve
```
Docker: `docker compose up -d --build --wait` (cùng hai biến). Kịch bản demo: `docs/demo_runbook.md`.

## Một tiến trình duy nhất
Service dùng worker nền và SQLite trong một tiến trình; không chạy nhiều bản sao cùng một file DB mà không kiểm chứng. Muốn mở rộng ngang, chuyển DB sang máy chủ riêng (chưa làm).

## Chọn mô hình chấm điểm (2026-12-07)
- Mặc định `scorer.kind: phobert` (cần `torch`, `transformers`, `underthesea` và trọng số ở `models/phobert_vihos/`).
- **Máy mới clone không có trọng số:** service vẫn lên nhưng chạy **chỉ bằng rule** (`/health` báo `model: degraded`). Train lại bằng `python -m src.moderation.train_phobert` (vài giờ trên CPU; trọng số mới có sha256 khác, phải cập nhật `expected_sha256_prefix`), hoặc đặt `MODERATION_SCORER_KIND=tfidf` sau khi `python tasks.py results`.
- Docker mặc định (`moderation`) dùng TF-IDF (`services/moderation/Dockerfile`, ảnh nhẹ không có torch). Muốn chạy PhoBERT CPU trong Docker, dùng profile riêng: `docker compose --profile phobert up -d --build --wait moderation-phobert`, cổng 8002, DB riêng `moderation-phobert-db` (`services/moderation/Dockerfile.phobert`, mount `./models` và `./results` chỉ đọc; chọn mô hình qua biến `MODERATION_SCORER_KIND`). Image này **chưa được build thử**.
- `retrain`/`promote` và nhãn phản hồi cho TF-IDF dùng `python tasks.py retrain`; để đưa nhãn phản hồi vào PhoBERT dùng `python -m src.moderation.train_phobert --feedback ... --output-dir <thư_mục_riêng>` (xem mục K1, không ghi đè `models/phobert_vihos/` và không tự kích hoạt).

## Chế độ Live Newsfeed và Gateway (pilot nội bộ)
- Đặt `RECOMMENDATION_MODE=live` kèm `RECOMMENDATION_API_TOKEN` và `RECOMMENDATION_ADMIN_TOKEN` (>= 16 ký tự); chạy một lệnh cả 3 service bằng `python tasks.py pilot`, kiểm thử đầu-cuối bằng `python scripts/pilot_e2e.py`.
- Tài liệu API và luồng tích hợp đầy đủ cho web/app xem `docs/INTEGRATION.md`. Ba file SQLite trong `var/` (`moderation.sqlite`, `newsfeed_live.sqlite`, `gateway.sqlite`) sao lưu bằng `sqlite3 <db> ".backup <đích>"`.
