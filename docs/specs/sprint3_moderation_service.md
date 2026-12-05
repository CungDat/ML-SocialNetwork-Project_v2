# Spec Sprint 3 - Moderation Service end-to-end

Trạng thái (2026-12-02): **đã duyệt** với các đề xuất ở mục 12 (câu 1-5). Câu 6-8 (tải thư viện, Docker, điều kiện đo) hỏi lại khi tới slice tương ứng.

## 1. Mục tiêu và mốc cắt
Xong khi: `docker compose up` → POST nội dung độc hại → nhận hành động → nội dung vào hàng đợi → moderator quyết định được. Hạn: **6/12** (mốc cắt phạm vi, kế hoạch mục 1 và tuần 3).

**Cổng cuối tuần 2 đã trượt** (chưa có bảng so sánh trên gold). Theo kế hoạch, hàng đợi/Postgres của tuần 3 rút thành **bảng đơn giản**. Spec này áp dụng điều đó: SQLite, không Redis, không Kafka. Vẫn giữ idempotency, retry và trace.

## 2. Phạm vi
| Mức | Nội dung |
|---|---|
| Lõi (phải có trước 6/12) | `/moderate`, `/health`, lưu case và quyết định, hàng đợi moderator, fallback rule-only, docker compose |
| Tiếp theo (cùng sprint nếu kịp) | worker xử lý job với retry + dead-letter, circuit breaker, `/metrics`, đo độ trễ |
| Không làm ở sprint này | UI moderator, retrain, strike/kháng nghị (chuyển sang tuần 4), Postgres, ONNX, PhoBERT trong service |

**Hệ quả của việc dùng TF-IDF trong service:** demo end-to-end chạy bằng baseline. Số liệu PhoBERT chỉ là kết quả offline cho đến khi làm slice 3.6.

## 3. Giả định
- Chỉ backend mạng xã hội và công cụ moderator gọi service; không mở cho người dùng cuối.
- Một tiến trình service, tải thấp (demo đồ án). SQLite một tiến trình ghi là đủ.
- `is_new_account` do bên gọi gửi; service không quản lý tài khoản.
- Ngưỡng và từ điển rule hiện chưa được duyệt; service phải chạy được với chúng nhưng không được che giấu điều đó.

## 4. Kiến trúc
```
HTTP (FastAPI) ─> ModerationService ─┬─> Scorer (TF-IDF + temperature)   [có thể lỗi/quá hạn]
                                     ├─> RuleSet (YAML)
                                     ├─> DecisionEngine
                                     └─> Store (SQLite: case, quyết định, job, review)
```
- `ModerationService` là mã Python thuần, test không cần HTTP.
- `Scorer` là giao diện: `score(text) -> p_toxic` đã hiệu chỉnh, kèm `model_version`. Thay PhoBERT sau này không đổi service.
- **Đồng nhất tiền xử lý:** scorer phải áp `normalize_text` với đúng cấu hình `configs/data.yaml` đã dùng khi train. Rule nhận văn bản gốc (tự chuẩn hóa).
- Artifact mô hình: file joblib và file hiệu chỉnh trong `results/`, mount chỉ đọc. Khi khởi động ghi sha256 vào bảng `model_versions`. Chỉ nạp joblib từ đường dẫn trong cấu hình (pickle không an toàn với file lạ).

File sẽ tạo:
```
services/moderation/{app.py, service.py, scorer.py, store.py, factory.py, breaker.py, worker.py, metrics.py}
configs/service.yaml
requirements-service.txt
services/moderation/Dockerfile, docker-compose.yml
scripts/demo_e2e.py, scripts/bench_latency.py
tests/test_service_*.py
```

## 5. API
| Endpoint | Nội dung |
|---|---|
| `POST /moderate` | vào: `content_id`, `content_version` (mặc định 1), `text`, `is_new_account`. ra: `case_id`, `action`, `label`, `zone`, `p_toxic` (null khi fallback), `degraded`, `queued`, `trace` |
| `GET /health` | tiến trình sống; trạng thái mô hình (`ok` / `degraded`); `thresholds_status`; số rule |
| `GET /queue` | case đang mở, sắp theo ưu tiên, có phân trang |
| `GET /cases/{id}` | văn bản, mọi quyết định máy, quyết định moderator |
| `POST /cases/{id}/review` | `action`, `label`, `reason`, `moderator_id`; chỉ áp cho case đang mở |
| `POST /events` (slice 3.4) | nhận bất đồng bộ, trả 202; worker xử lý |
| `GET /metrics` (slice 3.5) | bộ đếm theo action, degraded, độ dài hàng đợi, job chết; không chứa văn bản |

Lỗi: văn bản rỗng hoặc quá dài (giới hạn trong cấu hình) → 422. Cùng `content_id` + `content_version`, cùng văn bản → trả lại quyết định cũ. Cùng khóa, khác văn bản → 409. Review case đã đóng → 409.

Endpoint moderator (`/queue`, `/cases`, review) yêu cầu token đọc từ biến môi trường; thiếu cấu hình token thì các endpoint này bị tắt, không mở mặc định.

## 6. Quy tắc quyết định trong service
1. Bình thường: đúng `DecisionEngine` hiện có, không thêm logic.
2. **Ngưỡng placeholder:** khi `thresholds.status` là `placeholder`, `REMOVE` hạ thành `REVIEW`; trace ghi cả hành động gốc và lý do. (Đề xuất, mục 12.)
3. **Fallback rule-only** (mô hình lỗi, quá hạn hoặc breaker mở), `p_toxic = null`, `degraded = true`. Đề xuất:

| Tình huống | Hành động | Vào hàng đợi | Chấm lại khi mô hình về |
|---|---|---|---|
| Có rule HATE | `REVIEW` | có | có |
| Chỉ có rule OFFENSIVE | `LABEL` | không | có |
| Không rule | `ALLOW` | không | có |

Fallback không bao giờ `REMOVE`. Bảng này nằm trong cấu hình, không hard-code. Rủi ro: khi mô hình chết, nội dung độc hại không khớp rule được hiển thị cho đến khi chấm lại.

4. Chấm lại tạo **quyết định mới** nối vào case; không sửa quyết định cũ. Case đã có moderator quyết định thì máy không ghi đè.

## 7. Dữ liệu (SQLite)
| Bảng | Cột chính |
|---|---|
| `moderation_cases` | id, content_id, content_version (UNIQUE cặp này), text, text_sha256, status (`closed` / `open` / `resolved`), created_at |
| `decisions` | id, case_id, action, label, zone, p_toxic, degraded, trace_json, model_version_id, ruleset_sha256, created_at |
| `reviews` | id, case_id (UNIQUE), moderator_id, action, label, reason, created_at |
| `model_versions` | id, name, model_sha256, temperature, loaded_at |
| `rulesets` | sha256, content, loaded_at |
| `jobs` | id, case_id, kind (`moderate` / `rescore`), status (`pending` / `processing` / `done` / `dead`), attempts, next_attempt_at, lease_until, last_error |

- Kế hoạch ghi bảng `rules`; spec đổi thành `rulesets` chỉ lưu **bản chụp**. Nguồn rule vẫn là YAML được người duyệt, không sửa qua DB hay API.
- `decisions` và `reviews` chỉ thêm, không sửa.
- File DB nằm trong volume, git-ignore. Log không ghi văn bản.
- Nhãn moderator là dữ liệu cho vòng phản hồi (tuần 4), **không phải test vàng**; không trộn.

## 8. Hàng đợi moderator
- Vào hàng đợi khi hành động là `REVIEW`, hoặc `REMOVE` (để kiểm tra sau).
- Ưu tiên (tính lúc truy vấn): `severity[label] × max(p_toxic, p_floor) × (1 + age_hours / age_scale_hours)`. Hệ số trong cấu hình. `p_toxic` null dùng `p_floor`.
- Đảm bảo: case cũ cuối cùng sẽ nổi lên; hai moderator cùng xử lý một case thì người thứ hai nhận 409.

## 9. Độ tin cậy
- **Idempotency:** ràng buộc UNIQUE ở DB, không chỉ kiểm tra trong mã (chống đua).
- **Job:** lấy job bằng một câu cập nhật nguyên tử đặt `lease_until`; lease hết hạn thì lấy lại được (worker chết giữa chừng). Lỗi → backoff tăng dần; quá `max_attempts` → `dead`, giữ `last_error`.
- **Circuit breaker:** N lỗi hoặc quá hạn liên tiếp → mở trong T giây → rule-only; sau đó thử một request (half-open). N, T, timeout trong cấu hình.
- Lỗi ghi DB → 503; không trả quyết định chưa được lưu.

## 10. Test hàng rào (viết trước code)
- Đồng nhất: quyết định qua service trùng pipeline offline trên cùng văn bản (dùng test ViHOS nếu có dữ liệu, mẫu nhỏ nếu không).
- Idempotency: gửi lặp và gửi đồng thời chỉ tạo một case, một quyết định.
- Bảng fallback đầy đủ; fallback và ngưỡng placeholder không bao giờ ra `REMOVE`.
- Mô hình ném lỗi hoặc treo → vẫn trả lời, `degraded = true`.
- Review hai lần → 409; chấm lại không ghi đè quyết định moderator.
- Job: retry, dead-letter, lấy lại job hết lease. Đồng hồ được tiêm vào, không `sleep` trong test.
- Thiếu token → endpoint moderator không truy cập được.
- Hợp đồng request/response của từng endpoint.

## 11. Slice
| Slice | Nội dung | Mức | Ngày dự kiến |
|---|---|---|---|
| 3.1 | scorer, service, store, idempotency, fallback, cờ placeholder | lõi | 2-3/12 |
| 3.2 | FastAPI: moderate, health, queue, case, review, token | lõi | 3-4/12 |
| 3.3 | Dockerfile, compose, script demo end-to-end | lõi | 4-5/12 |
| 3.4 | events, worker, retry, dead-letter, breaker, rescore | tiếp theo | 5-6/12 |
| 3.5 | metrics, đo p50/p95 CPU, ghi kết quả bằng `write_report` | tiếp theo | 6/12 |
| 3.6 | PhoBERT scorer (và ONNX nếu độ trễ quá cao) | tùy chọn | sau mốc |

**3.1 xong (2026-12-02):** `services/moderation/` gồm scorer, store, service, factory; cấu hình `configs/service.yaml`; test `tests/test_service_core.py`, `tests/test_service_scorer.py` (có test đồng nhất với pipeline offline trên test ViHOS, bỏ qua nếu máy không có dữ liệu và mô hình). Chưa có HTTP. Chi tiết khi hiện thực: mô hình không nạp được thì service vẫn khởi động ở chế độ rule-only; lệnh chấm bị treo giữ một chỗ trong `max_inflight`, hết chỗ thì fallback ngay (`scorer_busy`) cho đến khi có breaker ở 3.4.

**3.2 xong (2026-12-02):** `services/moderation/app.py` với `/moderate`, `/health`, `/queue`, `/cases/{id}`, `/cases/{id}/review`; test `tests/test_service_api.py`; chạy bằng `python tasks.py serve`; đã gọi thử qua HTTP trên server thật ở máy cục bộ. Bổ sung so với mục 5:
- Response của `/moderate` có thêm `review` và `final_action`: `action` là quyết định máy, **backend phải áp `final_action`** (quyết định moderator thắng).
- Review: `action` thuộc ALLOW/LABEL/DEMOTE/REMOVE; nhãn CLEAN chỉ đi với ALLOW.
- Token: biến môi trường `MODERATOR_TOKEN`, header `Authorization: Bearer`; thiếu hoặc ngắn hơn 16 ký tự thì endpoint moderator trả 503.
- Lỗi 422 không trả lại giá trị client gửi.
- Hệ số ưu tiên hàng đợi trong `configs/service.yaml` là bản nháp.
- Giới hạn: một token chung, `moderator_id` do client tự khai; `/moderate` không xác thực nên service chỉ được mở trong mạng nội bộ; chưa giới hạn kích thước body hay tần suất.

**3.3 xong (2026-12-02):** `services/moderation/Dockerfile`, `docker-compose.yml`, `.dockerignore`, `scripts/demo_e2e.py`, test `tests/test_service_deploy.py`. **Tiêu chí mục 1 đã đạt:** `python scripts/demo_e2e.py --up` build image, chạy compose và đi hết đăng → hành động → hàng đợi → moderator quyết định. Đã kiểm tra tay thêm: container chạy bằng user thường, không chứa `data/` hay `.git`, xác suất khớp scorer trên máy ở các câu thử, case còn nguyên sau `down` rồi `up`. Điều kiện: máy chủ phải có sẵn `models/` và `results/` (mount chỉ đọc).

**3.4 xong (2026-12-02):** `services/moderation/breaker.py`, `services/moderation/worker.py`, `POST /events`; test `tests/test_service_worker.py` (đồng hồ giả). Đã thử tay: mất mô hình → fallback → khởi động lại có mô hình → worker chấm lại; `/events` chạy trong container. Chi tiết:
- Worker là **luồng nền trong tiến trình service** (không phải container riêng): một tiến trình ghi SQLite, dùng chung mô hình và breaker.
- Không gọi được mô hình (không nạp được, breaker mở, đầy chỗ) thì hoãn job, **không tính lần thử**; chỉ lỗi thật (ném lỗi, quá hạn, đầu ra sai) mới tính. Hết `max_attempts` → `dead`.
- Chấm lại có thể **đưa case ra khỏi hàng đợi** (ví dụ fallback `REVIEW` nhưng p thấp nên `DEMOTE`); case đã có moderator quyết định thì không đổi.
- `POST /events` trả `{case_id, status, replayed, final_action}`; gửi lại cùng khóa để xem trạng thái. `/moderate` đến trước worker thì quyết định ngay, chỉ một lần.
- `/health` thêm `breaker` và `jobs: {pending, dead}`. Job `moderate` bị `dead` thì case nằm ở `pending`, **chưa được kiểm duyệt**: cần theo dõi `jobs.dead`; chưa có cách đưa lại vào hàng.
- Schema DB lên phiên bản 2. DB tạo bởi bản cũ bị từ chối khi khởi động (đổi tên file hoặc xóa volume).

**3.5 mã xong (2026-12-02):** `GET /metrics` (văn bản Prometheus, chỉ số đếm lấy từ DB, không xác thực, `services/moderation/metrics.py`); `scripts/bench_latency.py` đo `/moderate` tuần tự qua HTTP, từ chối ghi nếu có quyết định degraded; kết quả ghi vào `results/` theo tên đích đo; test `tests/test_service_metrics.py`. Đã đo một lần mỗi đích: `results/latency_service_local.json` và `results/latency_service_docker.json` (không chép số vào tài liệu). Điều kiện đo và nhận định: **việc tay, chưa viết**.

**3.6 mã xong (2026-12-05), CHƯA chạy với trọng số thật:** `services/moderation/phobert_scorer.py`, bật bằng `scorer.kind: phobert` trong `configs/service.yaml`; kiểm sha256 trọng số; không tự quay về TF-IDF khi nạp lỗi. Test dùng mô hình tí hon tạo tại chỗ. Cần tải thư mục trọng số vào `models/`, đo độ trễ CPU (có thể phải tăng `scorer.timeout_s`) và chỉ chạy ngoài Docker (image chưa có torch).

Mỗi slice: test đỏ → code → `python tasks.py test` xanh → commit nhỏ. Nếu 3.3 chưa xong cuối ngày 6/12: kích hoạt cổng cắt (bỏ newsfeed sâu).

Ở lõi, job `rescore` được ghi vào bảng nhưng chỉ được xử lý từ slice 3.4.

**Đo độ trễ (3.5):** script gửi văn bản ViHOS test thật tuần tự vào service, ghi p50/p95/p99, số mẫu, warm-up, CPU, phiên bản. Điều kiện đo và nhận định do người viết (việc tay).

## 12. Cần bạn quyết định hoặc làm
| # | Câu hỏi | Đề xuất |
|---|---|---|
| 1 | SQLite thay Postgres? | Có (theo cổng cắt tuần 2); ghi Postgres là hướng phát triển |
| 2 | Mô hình trong service | TF-IDF trước, PhoBERT ở 3.6 |
| 3 | Bảng fallback ở mục 6 | như bảng |
| 4 | Hạ `REMOVE` thành `REVIEW` khi ngưỡng còn placeholder | Có. Hệ quả: demo không tự gỡ nội dung cho đến khi chọn ngưỡng trên gold |
| 5 | Kiểm duyệt trước hay sau khi đăng | Sau khi đăng. Đánh đổi: nội dung độc hại hiển thị trong khoảng ngắn trước khi có hành động; API đồng bộ vẫn cho phép backend chọn chặn trước |
| 6 | Cài fastapi, uvicorn, httpx; tải image Python cho Docker | Cần bạn đồng ý tải; phiên bản ghim sau khi cài và test |
| 7 | Bật Docker Desktop (đã cài, daemon đang tắt) | cần cho slice 3.3 |
| 8 | Ghi điều kiện đo độ trễ | việc tay, slice 3.5 |

## 13. Rủi ro
- **Thời gian:** còn khoảng 4 ngày cho ba slice lõi. Thứ tự đã đặt để cắt 3.4-3.6 mà vẫn đạt tiêu chí xong.
- **Chất lượng:** ngưỡng placeholder và rule nháp nên hành động của service chưa có giá trị đánh giá; không dùng demo làm bằng chứng hiệu quả.
- **SQLite:** không phù hợp nhiều tiến trình ghi; giữ truy cập DB sau lớp `Store` để đổi sau.
