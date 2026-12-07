# Báo cáo đợt 3 (Antigravity) — Hoàn thiện phần gợi ý bảng tin

- Nhánh: `antigravity/batch-3` (tách từ `e3190df`).
- Phạm vi: chỉ thay đổi trong thư mục dự án; không sửa/xóa `results/`, `data/`, `models/`, không chạm các mục đóng băng của `configs/newsfeed.yaml`, không chạm `configs/{thresholds,quality,rules}.yaml` hay mã kiểm duyệt.

## 1. Các mục đã làm và commit tương ứng

1. **`a0ba2be` — `/rank` giải thích được vì sao (`explain=True`)**
   - Thêm `_Model.predict_contrib` trong `services/recommendation/factory.py` gọi `booster.predict(..., pred_contrib=True)`.
   - Thêm `explain: bool = False` vào `RecommendationService.rank` (`services/recommendation/service.py`) và `RankIn` (`services/recommendation/app.py`).
   - Khi `explain=True`, mỗi phần tử trong `items` có thêm `reasons` (tối đa 3 nhóm feature có `|contribution|` lớn nhất theo `configs/newsfeed.yaml: robustness.ablation_groups`, bỏ cột bias cuối cùng) và `facts` (`is_friend`, `post_age_h`, `topic`, `author_id`, `post_clicks`, không bịa tên).
   - Khi `degraded=True`, `reasons` trả về `[]`. Khóa cache phân biệt rõ `explain=True` và `explain=False`.

2. **`5bf5614` — Đa dạng hóa tác giả/chủ đề (mặc định tắt)**
   - Thêm mục `diversity: {max_per_author: null, max_per_topic: null}` vào `configs/recommendation.yaml` kèm kiểm tra cấu hình trong `validate_recommendation_config`.
   - Thêm `max_per_author`, `max_per_topic` (`int >= 1 | None`) vào `RankIn` và `RecommendationService.rank`, hàm `apply_diversity_caps` duyệt theo thứ tự điểm, hoãn bài vượt trần và backfill khi chưa đủ `limit`.
   - Giữ nguyên điểm số, giữ nguyên quy tắc `DEMOTE` (cả ở chế độ fallback), bài bị loại bởi kiểm duyệt không bao giờ quay lại, khóa cache phân biệt theo trần đa dạng.

3. **`06febbd` — Đánh giá đúng kịch bản phục vụ (`serving_eval`)**
   - Thêm mục `serving_eval` (`k: 10`, `max_per_author: 2`, `max_per_topic: 4`, `bootstrap_samples: 2000`, `confidence: 0.95`) vào `configs/newsfeed.yaml` (không làm thay đổi `evaluation.approved_sha256`).
   - Thêm `src/newsfeed/serving_eval.py` và `scripts/eval_newsfeed_serving.py`: lấy đúng tập ứng viên mà `RecommendationService` sinh tại `as_of` mặc định cho từng user, so sánh 7 hệ thống (`random`, `newest`, `popular`, `heuristic`, `lambdamart`, `lambdamart_diverse`, `oracle_reference`), tính trung bình `sigmoid(oracle_scores)` (ghi nhãn rõ là *mức hấp dẫn thật theo bộ mô phỏng, không phải CTR thật*), số tác giả/chủ đề khác nhau, tỉ lệ bài bạn bè, tuổi bài trung bình và khoảng bootstrap ghép cặp theo user cho `lambdamart - best_baseline`.
   - Ghi báo cáo bằng `write_report(..., simulated_report=True)` vào `results/simulated/newsfeed_serving.json` (và `.md`); không chạy script để ghi vào `results/` thật (test chạy trên dữ liệu tí hon trong `tmp_path`).
   - Thêm `("scripts/eval_newsfeed_serving.py",)` vào `tasks.py: NEWSFEED_STEPS`.
   - Hàng rào import `oracle`: `src/newsfeed/serving_eval.py` không import `oracle` (nhận hàm truyền từ script); cập nhật `tests/test_newsfeed_ranker.py` chỉ cho phép đúng 2 script đánh giá (`scripts/eval_newsfeed.py`, `scripts/eval_newsfeed_serving.py`) và vẫn cấm tuyệt đối `src/` và `services/`. Cập nhật lát cắt `log[-len(tasks.NEWSFEED_STEPS):]` trong `tests/test_newsfeed_robustness.py` để khớp danh sách 5 bước mới trong `NEWSFEED_STEPS`.

4. **`0739803` — Giao diện demo newsfeed (`services/newsfeed_ui`)**
   - Thêm tham số `ranker: "model" | "newest"` vào `/rank` (cập nhật cache key, giữ lọc moderation, `DEMOTE` và trần đa dạng) để so sánh trực tiếp ở phía server thay vì tự sắp ở client.
   - Thêm `services/newsfeed_ui/{__init__.py, client.py, app.py}` và lệnh `python tasks.py ui-feed` (chỉ gắn `127.0.0.1`, tắt telemetry).
   - Băng cảnh báo `DỮ LIỆU MÔ PHỎNG` luôn hiển thị; so sánh song song feed LambdaMART kèm giải thích và feed `newest`; bật/tắt trần đa dạng; khu thử tác động kiểm duyệt (`DEMOTE`/`REVIEW`/`REMOVE`) và tùy chọn gọi `/moderate` thật tới Moderation Service (mặc định `http://127.0.0.1:8000`, báo lỗi rõ nếu service kia chưa chạy).
   - `client.py` không import `streamlit` (đã test bằng `TestClient`); `app.py` không dùng `st.markdown`/`st.html`/`unsafe_allow_html`, chỉ hiển thị văn bản người dùng nhập bằng `st.text` (đã test bằng `AppTest`).

5. **`20ca4ac` — Tài liệu newsfeed và render báo cáo**
   - Thêm `docs/report/newsfeed_template.md` (tiếng Việt có dấu, nhãn `DỮ LIỆU MÔ PHỎNG`, sơ đồ mermaid, bảng 21 feature theo 6 nhóm, offline vs serving eval, chống rò rỉ, ví dụ API, kết nối kiểm duyệt, hạn chế, câu hỏi bảo vệ, hướng dẫn demo; toàn bộ số liệu dùng cú pháp `{{file|path|fmt}}`, không gõ tay số liệu, không khẳng định mô hình tốt hơn khi chưa có số).
   - Cập nhật `scripts/build_report.py`: giữ nguyên `render_template(..., allow_missing=False)` nghiêm ngặt cho `draft_template.md`, thêm `allow_missing=True` (hiện `_(chưa có số liệu)_` khi thiếu file/khóa) để render `docs/report/newsfeed_template.md` thành `results/report/newsfeed.md`.
   - Thêm liên kết `docs/report/newsfeed_template.md`, lệnh `scripts/eval_newsfeed_serving.py` và `python tasks.py ui-feed` vào `README.md`.

## 2. Kết quả kiểm thử

- `python tasks.py lint`: đạt (mã thoát 0).
- `python tasks.py test`: **1240 passed, 4 skipped** (bao gồm 15 test mới trong `tests/test_batch3.py`).

## 3. Những gì chưa kiểm

- Chưa chạy `scripts/eval_newsfeed_serving.py` trên dữ liệu đầy đủ để sinh `results/simulated/newsfeed_serving.json` (theo đúng yêu cầu không sửa/ghi `results/`; khi người dùng chạy `python tasks.py results` và `python tasks.py report` từ nhánh sạch thì bảng phục vụ trong `results/report/newsfeed.md` sẽ tự điền số liệu).
- Chưa mở trình duyệt thật để kiểm tra trực quan bố cục Streamlit (`python tasks.py ui-feed` kết nối đồng thời hai tiến trình `serve-rec` và `serve`); mới kiểm chứng tự động bằng `FastAPI TestClient` và Streamlit `AppTest`.
