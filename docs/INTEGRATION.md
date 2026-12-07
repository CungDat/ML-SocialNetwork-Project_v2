# Hướng dẫn Tích hợp cho Backend Web/App (`Moderation + Live Feed + Gateway`)

Tài liệu này dành cho nhóm phát triển web/app tích hợp phần AI kiểm duyệt tiếng Việt và gợi ý bảng tin ở chế độ **pilot nội bộ** (`RECOMMENDATION_MODE=live`). Mọi service chỉ mở trên `127.0.0.1` trong mạng tin cậy.

---

## 1. Kiến trúc và thứ tự gọi

```mermaid
sequenceDiagram
    participant App as Backend Web/App
    participant GW as Gateway (:8200)
    participant Mod as Moderation (:8000)
    participant Feed as Live Feed (:8100)

    App->>Feed: PUT /users/{user_id}, PUT /friendships
    App->>GW: POST /posts (post_id, author_id, text, topic)
    GW->>Mod: POST /moderate (nội dung văn bản)
    Mod-->>GW: action / final_action (ALLOW | DEMOTE | REVIEW | REMOVE)
    GW->>Feed: POST /posts (CHỈ gửi metadata + moderation_action, KHÔNG gửi text)
    GW-->>App: 200 synced (hoặc 202 pending_sync nếu dịch vụ tạm gián đoạn)

    App->>Feed: POST /rank (user_id, limit, explain, cursor)
    Feed-->>App: items + request_id + next_cursor + ranker_used
    App->>Feed: POST /impressions/batch (request_id, vị trí hiển thị)
    App->>Feed: POST /events (click / like / comment)

    Note over GW,Mod: Worker của Gateway định kỳ đọc GET /changes (review, kháng nghị, rescore) và PATCH /posts/{post_id}/moderation sang Feed
```

**Thứ tự gọi chuẩn của backend:**
1. Khi có người dùng mới hoặc đổi quan hệ bạn bè: gọi `PUT /users/{user_id}`, `PUT /friendships`, `DELETE /friendships` tới Live Feed.
2. Khi người dùng đăng bài mới hoặc sửa bài (`content_version >= 2`): gọi `POST /posts` tới **Gateway** (không gọi thẳng `POST /posts` của Feed để tránh bỏ qua kiểm duyệt). Nội dung văn bản chỉ lưu ở Moderation và **không bao giờ** gửi sang Feed.
3. Khi người dùng mở bảng tin: gọi `POST /rank` tới Live Feed, dùng `next_cursor` để phân trang.
4. Khi bài thực sự hiển thị trên màn hình và khi người dùng tương tác: gọi `POST /impressions/batch` (hoặc `POST /impressions`) và `POST /events` kèm `request_id` nhận từ `/rank`.
5. Khi người dùng báo cáo hoặc kháng nghị: gọi `POST /cases/{case_id}/report` hoặc `POST /cases/{case_id}/appeal` tới Moderation. Quyết định duyệt tay và kết quả kháng nghị sẽ được Gateway đồng bộ tự động sang Feed (có thể chủ động gọi `POST /sync` nếu cần).

---

## 2. Xác thực bằng Bearer Token

Mọi endpoint (trừ `/health` và `/metrics`) yêu cầu header `Authorization: Bearer <token>`, độ dài tối thiểu **16 ký tự**, các token phải khác nhau theo vai trò:

| Biến môi trường | Dịch vụ | Vai trò / Phạm vi |
|---|---|---|
| `BACKEND_TOKEN` | Moderation (`:8000`) | Backend gọi `/moderate`, `/events`, `/cases/{case_id}/appeal`, `/cases/{case_id}/report` |
| `MODERATOR_TOKEN` | Moderation (`:8000`) | Moderator/Quản trị gọi `/queue`, `/cases/{case_id}`, `/review`, `/appeals`, `/export/*`, `/jobs/requeue`, `/authors/*`, `/changes` |
| `RECOMMENDATION_API_TOKEN` | Live Feed (`:8100`) | Backend gọi `/users/*` (PUT), `/friendships`, `/posts*`, `/impressions*`, `/events`, `/rank` |
| `RECOMMENDATION_ADMIN_TOKEN` | Live Feed (`:8100`) | Quản trị gọi `GET /stats`, `DELETE /users/{user_id}` |
| `GATEWAY_API_TOKEN` | Gateway (`:8200`) | Backend gọi `POST /posts`, `POST /sync` |

---

## 3. Danh sách Endpoint đầy đủ

### 3.1. Gateway Service (`http://127.0.0.1:8200`)

- `GET /health`: kiểm tra trạng thái gateway và số việc đang chờ trong outbox (`pending_outbox`).
- `POST /posts` *(Bearer `GATEWAY_API_TOKEN`)*: đăng bài mới hoặc sửa bài (`content_version >= 2`, tự ẩn bài bên feed trong lúc chờ kiểm duyệt lại).
  - Request:
    ```json
    {"post_id": "p_101", "author_id": "u_1", "text": "Chào buổi sáng!", "topic": "life", "created_at": 1700000100, "content_version": 1, "is_new_account": false}
    ```
  - Response `200` (hoặc `202` nếu một dịch vụ tạm gián đoạn, việc nằm bền trong SQLite outbox):
    ```json
    {"post_id": "p_101", "content_version": 1, "status": "synced", "moderation_action": "ALLOW", "case_id": 12}
    ```
- `POST /sync` *(Bearer `GATEWAY_API_TOKEN`)*: xả ngay outbox đang chờ và kéo `GET /changes` mới nhất từ Moderation sang Feed.

### 3.2. Live Recommendation Service (`http://127.0.0.1:8100`, `RECOMMENDATION_MODE=live`)

- `GET /health`: trả `status`, `mode: "live"`, `simulated: false`, `model` (`<bundle_id>` | `"none"` | `"error"`), `model_error`, `default_ranker` (`"heuristic"` | `"model"`).
- `PUT /users/{user_id}` *(Bearer `RECOMMENDATION_API_TOKEN`)*: tạo/cập nhật người dùng (`{"created_at": 1700000000}`).
- `DELETE /users/{user_id}` *(Bearer `RECOMMENDATION_ADMIN_TOKEN`)*: xóa toàn bộ dữ liệu của người dùng (bài viết, quan hệ, lượt hiển thị, phản ứng, `feed_requests`, bản ghi user) khỏi SQLite và dựng lại ngay bộ đếm trong bộ nhớ.
- `PUT /friendships` *(Bearer `RECOMMENDATION_API_TOKEN`)*: kết bạn (`{"user_a": "u_1", "user_b": "u_2", "created_at": 1700000010}`).
- `DELETE /friendships` *(Bearer `RECOMMENDATION_API_TOKEN`)*: hủy kết bạn (`{"user_a": "u_1", "user_b": "u_2"}`).
- `POST /posts` *(Bearer `RECOMMENDATION_API_TOKEN`)*: tạo metadata bài viết (chủ yếu do Gateway gọi; chủ đề thiếu tự gán `"__unknown__"`).
  - Request: `{"post_id": "p_101", "author_id": "u_1", "topic": "life", "created_at": 1700000100, "moderation_action": "ALLOW"}`
- `PATCH /posts/{post_id}/moderation` *(Bearer `RECOMMENDATION_API_TOKEN`)*: cập nhật hành động kiểm duyệt (`{"moderation_action": "ALLOW" | "DEMOTE" | "REVIEW" | "REMOVE" | null}`). Đặt `null` sẽ ẩn bài (fail-closed).
- `DELETE /posts/{post_id}` *(Bearer `RECOMMENDATION_API_TOKEN`)*: xóa bài khỏi tập ứng viên.
- `POST /impressions` *(Bearer `RECOMMENDATION_API_TOKEN`)*: ghi 1 lượt hiển thị (idempotent theo `event_id`).
- `POST /impressions/batch` *(Bearer `RECOMMENDATION_API_TOKEN`)*: ghi nhiều lượt hiển thị (tối đa `live.max_impression_batch=100`) trong một giao dịch nguyên tử, idempotent theo `event_id`.
  - Request:
    ```json
    {"items": [{"event_id": "imp-1", "request_id": "req_abc", "user_id": "u_2", "post_id": "p_101", "position": 0, "shown_at": 1700000200}]}
    ```
  - Response: `{"recorded": 1, "duplicates": 0, "total": 1}`
- `POST /events` *(Bearer `RECOMMENDATION_API_TOKEN`)*: ghi phản ứng `click` | `like` | `comment` (idempotent theo `event_id`).
  - Request: `{"event_id": "ev-1", "request_id": "req_abc", "user_id": "u_2", "post_id": "p_101", "type": "click", "at": 1700000210}`
- `POST /rank` *(Bearer `RECOMMENDATION_API_TOKEN`)*: xếp hạng bảng tin cho người dùng thật.
  - Request:
    ```json
    {"user_id": "u_2", "limit": 10, "explain": true, "max_per_author": 2, "max_per_topic": 4, "ranker": null, "cursor": null}
    ```
  - Response:
    ```json
    {
      "user_id": "u_2", "request_id": "req_abc", "ranker_used": "heuristic",
      "simulated": false, "degraded": false, "cached": false,
      "n_removed_by_moderation": 0, "next_cursor": "req_abc:10",
      "items": [{"post_id": "p_101", "score": 1.42, "demoted": false, "reasons": [...], "facts": {...}}]
    }
    ```
- `GET /stats` *(Bearer `RECOMMENDATION_ADMIN_TOKEN`)*: thống kê số feed, lượt hiển thị và lượt click theo từng `ranker_used`.

### 3.3. Moderation Service (`http://127.0.0.1:8000`)

- `GET /health`: trạng thái dịch vụ, trạng thái mô hình (`ok`/`degraded`), breaker, hàng đợi job, `thresholds_status`, `backend_auth`.
- `GET /metrics`: chỉ số Prometheus dạng plain text.
- `POST /moderate` *(Bearer `BACKEND_TOKEN`)*: chấm điểm đồng bộ và trả `case_id`, `action`, `final_action`, `label`, `p_toxic`, `degraded`, `queued`, `trace`.
- `POST /events` *(Bearer `BACKEND_TOKEN`)*: gửi kiểm duyệt bất đồng bộ (`202 Accepted`), worker nền sẽ xử lý.
- `POST /cases/{case_id}/appeal` *(Bearer `BACKEND_TOKEN`)*: gửi kháng nghị cho case đã bị moderator hạn chế (`201 Created`).
- `POST /cases/{case_id}/report` *(Bearer `BACKEND_TOKEN`)*: báo cáo nội dung từ người dùng (`reporter_id`, `reason`; mỗi người báo một lần, `201 Created`).
- `GET /queue` *(Bearer `MODERATOR_TOKEN`)*: lấy trang hàng đợi chờ duyệt theo độ ưu tiên (`limit`, `offset`).
- `GET /cases/{case_id}` *(Bearer `MODERATOR_TOKEN`)*: xem chi tiết case, lịch sử quyết định, review, kháng nghị.
- `POST /cases/{case_id}/review` *(Bearer `MODERATOR_TOKEN`)*: ghi quyết định của moderator (`action`, `label`, `reason`, `moderator_id`).
- `GET /appeals` *(Bearer `MODERATOR_TOKEN`)*: danh sách kháng nghị đang mở.
- `POST /appeals/{appeal_id}/resolve` *(Bearer `MODERATOR_TOKEN`)*: chốt kháng nghị (`outcome`: `"upheld"` | `"overturned"`, `moderator_id`, `reason`).
- `GET /authors/{author_id}/strikes` *(Bearer `MODERATOR_TOKEN`)*: số strike còn hiệu lực của tác giả.
- `POST /jobs/requeue` *(Bearer `MODERATOR_TOKEN`)*: đưa lại các job `dead` về hàng chờ.
- `GET /export/labels` *(Bearer `MODERATOR_TOKEN`)*: xuất nhãn moderator đã duyệt (`after`, `limit`).
- `GET /export/sample` *(Bearer `MODERATOR_TOKEN`)*: lấy mẫu ngẫu nhiên case để ước lượng prevalence (`n`, `seed`).
- `GET /export/ops` *(Bearer `MODERATOR_TOKEN`)*: tổng hợp chỉ số vận hành chủ động (proactive).
- `GET /changes` *(Bearer `MODERATOR_TOKEN`)*: đọc các case có thay đổi `final_action` (duyệt tay, kháng nghị, rescore) từ mốc `since` để Gateway đồng bộ sang Feed.

---

## 4. Mã lỗi, thử lại và giới hạn

| Mã HTTP | Ý nghĩa | Cách backend xử lý |
|---|---|---|
| `401` | Thiếu hoặc sai Bearer token / sai vai trò | Kiểm tra cấu hình token, **không** thử lại tự động. |
| `404` | Không tìm thấy `user_id`, `post_id` hoặc `case_id` | Đồng bộ lại thực thể còn thiếu (vd `PUT /users/{id}`) trước khi gửi lại. |
| `409` | Xung đột idempotency / case đã đóng / báo cáo trùng | Giữ nguyên trạng thái hiện tại, không thử lại. |
| `413` | Body vượt `max_body_bytes` (Moderation: 32KB; Feed/Gateway: 256KB) | Cắt nhỏ batch (vd giảm số phần tử trong `/impressions/batch`). |
| `422` | Sai định dạng / giá trị không hợp lệ / chưa có mô hình live được promote | Sửa payload phía client, không thử lại nguyên trạng. |
| `429` | Vượt giới hạn tần suất (kèm header `Retry-After`) | Chờ đúng số giây trong `Retry-After` rồi thử lại (exponential backoff). |
| `500` / `503` | Lỗi tạm thời hoặc DB bận | Thử lại có backoff; mọi API ghi đều idempotent theo `event_id` hoặc `(content_id, content_version)`. |

**Giới hạn tần suất mặc định ở chế độ live:** `12000` req/phút/IP (dành cho 1 backend dùng chung IP) và `600` req/phút/user; khuyến nghị gom lượt hiển thị qua `POST /impressions/batch`.

---

## 5. Xóa dữ liệu người dùng và sao lưu

- **Xóa dữ liệu người dùng bên Feed:** gọi `DELETE /users/{user_id}` bằng `RECOMMENDATION_ADMIN_TOKEN`. SQLite chạy `PRAGMA secure_delete=ON` + `wal_checkpoint(TRUNCATE)` và bộ nhớ dựng lại ngay lập tức.
- **Che văn bản cá nhân bên Moderation:** chạy định kỳ `python tasks.py redact --enable --days 90` (xem `docs/OPERATIONS.md`).
- **Sao lưu an toàn với SQLite WAL:** dùng `sqlite3 <db> ".backup <đích>"` cho cả 3 file DB trong `var/` (`moderation.sqlite`, `newsfeed_live.sqlite`, `gateway.sqlite`).

---

## 6. Chạy thử toàn bộ hệ thống cục bộ

- Khởi chạy cả 3 service một lệnh (chỉ `127.0.0.1`):
  ```powershell
  python tasks.py pilot
  ```
- Chạy kiểm tra đầu-cuối tự động (dùng DB tạm, không cần PhoBERT/Docker):
  ```powershell
  python scripts/pilot_e2e.py
  ```
