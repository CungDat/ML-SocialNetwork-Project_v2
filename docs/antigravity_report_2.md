# Báo cáo đợt 2: giới hạn tần suất, Docker PhoBERT và ONNX (Antigravity)

Nhánh `antigravity/batch-2` (dựa trên `main` mới nhất). Mỗi mục là một commit nhỏ, viết test đỏ trước, không gõ tay số liệu đo, không cài phần mềm/tải mô hình, không sửa/xóa test sẵn có và không đổi `scorer.kind` mặc định (`phobert`). Bộ test mới nằm ở `tests/test_batch2.py`.

## 1. Giới hạn tần suất (`f14dbc3`)
- **Đã làm:**
  - Thêm `RateLimiter` (cửa sổ trượt trong bộ nhớ, `OrderedDict` + `deque` + `threading.Lock`, không thêm phụ thuộc ngoài) trong `services/security.py`. Kiểm tra nguyên tử trên mọi khóa của một request (request bị từ chối ở khóa này không đốt hạn mức của khóa kia), đẩy khóa ít dùng nhất (LRU) khi chạm `max_keys` để bộ nhớ có trần cố định.
  - Áp cho `POST /moderate`, `POST /events` (theo IP và `author_id` nếu có), `POST /cases/{case_id}/report` (theo IP và `reporter_id`), `POST /cases/{case_id}/appeal` (theo IP). Không chặn `/health`, `/metrics` hay endpoint moderator.
  - Vượt ngưỡng trả HTTP `429` kèm header `Retry-After` (số nguyên giây >= 1), không ghi DB và không trả lại văn bản người dùng.
  - Cấu hình trong `configs/service.yaml` (`rate_limit`, mặc định `enabled: false`), kiểm hợp lệ trong `validate_service_config`.
  - Cập nhật `docs/OPERATIONS.md` nêu rõ giới hạn: chỉ có hiệu lực trong **một tiến trình**, và khi chạy sau reverse proxy thì IP nhìn thấy (`request.client.host`) là **IP của proxy** (cố ý không tin `X-Forwarded-For` chưa xác thực để tránh giả mạo).
- **File:** `configs/service.yaml`, `services/security.py`, `services/moderation/app.py`, `services/moderation/service.py`, `docs/OPERATIONS.md`, `tests/test_batch2.py`.
- **Cách kiểm:** test đơn vị và HTTP trong `tests/test_batch2.py` dùng đồng hồ giả (không `sleep`), gồm kiểm tra mặc định tắt, 429 + `Retry-After` + hồi phục sau cửa sổ, tách biệt IP / `author_id` / `reporter_id` / `/appeal`, chặn trần `max_keys` khi flood nhiều khóa, và cấu hình sai bị từ chối.

## 2. Image Docker cho PhoBERT (`8b01aca`)
- **Đã làm:**
  - Thêm `services/moderation/Dockerfile.phobert` cài `requirements-service.txt`, `torch==2.6.0` từ index CPU (`https://download.pytorch.org/whl/cpu`), `transformers==5.23.0` và `underthesea==9.5.0` (khớp phiên bản ghim ở `requirements-train.txt`). Chạy bằng user không đặc quyền `USER app`, chỉ copy `src/`, `services/`, `configs/`, không đóng gói trọng số hay token.
  - Image mặc định `services/moderation/Dockerfile` và `.dockerignore` giữ nguyên hoàn toàn (không phình ra).
  - Thêm service `moderation-phobert` trong `docker-compose.yml` thuộc profile `phobert`, mount chỉ đọc `./models:/app/models:ro` và `./results:/app/results:ro`, volume `moderation-db:/app/var`, cổng `127.0.0.1:8000:8000`, chọn mô hình qua biến `MODERATION_SCORER_KIND` (mặc định `phobert` trong profile này).
  - Bổ sung kiểm tra `MODERATION_SCORER_KIND` ngay trong `services/moderation/factory.py:service_config()` (dùng `VALID_SCORER_KINDS` chung với `validate_service_config`) để giá trị lạ bị từ chối ngay khi đọc cấu hình.
  - Cập nhật hướng dẫn chạy profile `phobert` trong `docs/OPERATIONS.md`.
- **File:** `services/moderation/Dockerfile.phobert`, `docker-compose.yml`, `services/moderation/factory.py`, `services/moderation/service.py`, `docs/OPERATIONS.md`, `tests/test_batch2.py`.
- **Chưa kiểm:** **Chưa build image Docker và chưa chạy `docker compose --profile phobert up`** vì Docker trên máy này đang hỏng và không cài/tải gói từ mạng. Đã kiểm tra cấu trúc Dockerfile, `docker-compose.yml`, `.dockerignore` và hành vi `MODERATION_SCORER_KIND` qua pytest (`tests/test_batch2.py`, `tests/test_service_deploy.py`).

## 3. Xuất ONNX và scorer `onnx` (`477acc1`)
- **Đã làm:**
  - Thêm `services/moderation/onnx_scorer.py` (`OnnxPhoBertScorer`) cùng giao diện (`model_version`, `model_sha256`, `temperature`, `score(text)`), kiểm `expected_sha256_prefix` và khoảng nhiệt độ, import trễ `onnxruntime` và `transformers` bên trong `load()`, pad theo độ dài thật (`padding=True`) và chỉ truyền các tensor đầu vào mà session khai báo (`np.int64`).
  - Thêm mục `scorer.onnx` trong `configs/service.yaml` (giữ nguyên `scorer.kind: phobert` mặc định), thêm `"onnx"` vào `VALID_SCORER_KINDS` và nhánh `_load_onnx` trong `services/moderation/factory.py` (nạp lỗi -> `None` / rule-only, không lặng lẽ quay về TF-IDF).
  - Thêm `scripts/export_onnx.py` xuất `models/phobert_vihos` sang `model_fp32.onnx` (trục `batch` và `seq` động) và lượng tử hóa động INT8 (`model_int8.onnx`), so độ lệch điểm (`max_abs_diff`, `mean_abs_diff`, `p95_abs_diff`, `p99_abs_diff`, `sign_agreement_at_0.5`) và độ trễ với `PhoBertScorer`, ghi kết quả qua `write_report` (có `--smoke` ghi vào `results/smoke/`). Import trễ `onnx`/`onnxruntime`; nếu thiếu thì báo lỗi rõ ràng và thoát mã `2` (không tự `pip install`).
- **File:** `configs/service.yaml`, `services/moderation/onnx_scorer.py`, `services/moderation/factory.py`, `services/moderation/service.py`, `scripts/export_onnx.py`, `tests/test_batch2.py`.
- **Chưa kiểm:** Trên máy hiện tại chưa cài `onnx` và `onnxruntime` (không tự cài theo quy định). Vì vậy:
  - Test end-to-end `test_export_onnx_and_int8_end_to_end_on_tiny_model` được bỏ qua qua `pytest.importorskip`.
  - Chưa chạy `scripts/export_onnx.py` trên trọng số thật `models/phobert_vihos`, chưa có file kết quả đo độ lệch/độ trễ ONNX trong `results/` và `scorer.onnx.expected_sha256_prefix` đang để `null` (điền sau khi xuất thật).
  - Đã kiểm đầy đủ không cần `onnxruntime`: import trễ, `OnnxPhoBertScorer` (dynamic padding độ dài thật, lọc input, kiểm sha256, hiệu chỉnh nhiệt độ) với session giả + tokenizer thật, nhánh `factory.load_scorer` với `kind="onnx"`, và `compare_scorers` với đồng hồ giả.

## Sau review (Claude)
- Compose: `moderation` không có profile nên `--profile phobert up` chạy cả hai và đụng cổng 8000; đã đổi `moderation-phobert` sang cổng 8002 và volume `moderation-phobert-db`.

## Kiểm tra tổng thể
- `python tasks.py lint`: xanh.
- `python tasks.py test`: chạy toàn bộ bộ test sau các thay đổi.
- Không đụng tới `results/`, `data/`, `models/`, `configs/{thresholds,quality,rules}.yaml`, `placeholder_cap.allow_auto_remove`, `docs/community_standards.md`; không `git push`, không gộp `main`, không `git add -A`, không `promote --yes`.
