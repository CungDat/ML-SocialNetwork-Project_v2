# Gợi ý Bảng tin (Newsfeed Ranking) — DỮ LIỆU MÔ PHỎNG

> **Lưu ý quan trọng:** Toàn bộ dữ liệu, huấn luyện, đánh giá và giao diện demo trong tài liệu này đều chạy trên **DỮ LIỆU MÔ PHỎNG** (`synthetic=true`). Mọi số liệu trong bảng được `python tasks.py report` điền tự động từ `results/simulated/*.json`; không nhập tay số liệu. Các nhận định đánh giá chỉ được kết luận dựa trên số liệu thực tế sau khi chạy đủ các bước tái tạo kết quả.

---

## 1. Bài toán

Trong mạng xã hội, khi một người dùng mở bảng tin tại thời điểm `now`, có thể có hàng trăm bài viết mới xuất hiện trong cửa sổ thời gian gần đây (mặc định 48 giờ, không tính bài của chính người dùng và bài đã xem). Nếu chỉ xếp theo thời gian mới nhất, người dùng dễ bỏ lỡ bài của bạn bè hoặc chủ đề quan tâm; ngược lại, nếu chỉ tối ưu điểm dự đoán đơn thuần, bảng tin có thể bị lặp quá nhiều bài từ cùng một tác giả hoặc một chủ đề.

Mục tiêu của module Newsfeed Ranking là:
1. Sinh tập ứng viên hợp lệ cho người dùng tại thời điểm `now`.
2. Tính đặc trưng đúng thời điểm (*point-in-time*) từ lịch sử tương tác quá khứ.
3. Chấm điểm và xếp hạng bằng mô hình học xếp hạng (*Learning-to-Rank*, LightGBM LambdaMART) để chọn ra `limit` bài đầu tiên.
4. Giải thích được vì sao mỗi bài được xếp cao (`explain=true`) và hỗ trợ giới hạn đa dạng theo tác giả/chủ đề (`max_per_author`, `max_per_topic`).
5. Tích hợp kết quả kiểm duyệt nội dung (`REMOVE`, `REVIEW`, `DEMOTE`) trước và trong quá trình xếp hạng, kèm cơ chế dự phòng (*fallback*) khi mô hình gặp sự cố.

---

## 2. Sơ đồ luồng tổng quan

```mermaid
flowchart TD
    A["Dữ liệu MÔ PHỎNG (users, friendships, posts, impressions, events)"] --> B["FeatureState point-in-time (chỉ nạp sự kiện < t)"]
    B --> C["Chia tập theo thời gian: warmup | train | val | test (kèm vùng đệm embargo)"]
    C --> D["Huấn luyện LightGBM LambdaMART (chọn siêu tham số trên val)"]
    D --> E["Lưu mô hình ranker.txt + ranker.json (kiểm tra sha256 dữ liệu)"]
    E --> F["RecommendationService (/rank)"]
    G["Moderation Service (/moderate)"] -->|"ALLOW / DEMOTE / REVIEW / REMOVE"| F
    F --> H["Lọc exclude_actions (REMOVE, REVIEW)"]
    H --> I["Chấm điểm LambdaMART hoặc ranker='newest' / fallback degraded"]
    I --> J["Áp dụng DEMOTE + Trần đa dạng (max_per_author, max_per_topic + backfill)"]
    J --> K["Trả top-k kèm reasons (pred_contrib) & facts nếu explain=true"]
    K --> L["Demo UI Streamlit (python tasks.py ui-feed)"]
```

---

## 3. Vì sao dùng dữ liệu mô phỏng?

Dự án sử dụng bộ sinh dữ liệu mô phỏng (`src/newsfeed/simulate.py`, mô tả chi tiết tại `docs/data_cards/newsfeed_sim.md`) vì các lý do thực tế sau:
- **Không có log hành vi mạng xã hội thật** (lượt hiển thị, click, like, comment gắn với đồ thị bạn bè và mốc thời gian) có thể công khai hợp pháp trong phạm vi đồ án.
- **Bảo vệ quyền riêng tư:** không thu thập hay lưu dữ liệu hành vi cá nhân của người dùng thật.
- **Kiểm chứng quy trình kỹ thuật và chống rò rỉ:** bộ sinh tách rõ bảng quan sát được (`users`, `friendships`, `posts`, `impressions`, `events`) và bảng biến ẩn (`latent/`: sở thích thật, chất lượng bài thật, độ thân thiết). Nhờ đó có thể kiểm tra xem pipeline có bị rò rỉ dữ liệu hay thiên lệch vị trí hay không, đồng thời có trần tham chiếu (`oracle_reference`) để biết khoảng cách tới mức tối đa trên cùng thế giới mô phỏng.

**Ranh giới kết luận:** kết quả trên dữ liệu mô phỏng chỉ chứng minh pipeline, mô hình và phép đo hoạt động nhất quán trên dữ liệu giả lập; **không** dùng để khẳng định hiệu quả trên người dùng thật.

---

## 4. Bảng đặc trưng (21 feature) theo 6 nhóm

Tất cả 21 feature trong `src/newsfeed/features.py` được chia thành 6 nhóm không chồng lấp (khai báo tại `configs/newsfeed.yaml: robustness.ablation_groups`) để vừa đánh giá ablation vừa nhóm lý do giải thích (`pred_contrib`):

| Nhóm feature | Tên feature | Ý nghĩa (tiếng Việt) |
|---|---|---|
| **Quan hệ bạn bè (`friendship`)** | `is_friend` | Tác giả có phải bạn bè của người xem hay không (`0` hoặc `1`). |
| | `common_friends` | Số bạn chung giữa người xem và tác giả. |
| | `friends_clicked_post` | Số bạn bè của người xem đã click bài viết này trước thời điểm `t`. |
| **Lịch sử với tác giả (`author_history`)** | `viewer_author_impressions` | Số lần người xem đã thấy bài của tác giả này trước `t`. |
| | `viewer_author_clicks` | Số lần người xem đã click bài của tác giả này trước `t`. |
| | `viewer_author_likes` | Số lần người xem đã like bài của tác giả này trước `t`. |
| | `viewer_author_comments` | Số lần người xem đã bình luận bài của tác giả này trước `t`. |
| | `viewer_author_ctr` | Tỉ lệ click có làm trơn (smoothed CTR) của người xem với tác giả. |
| | `author_impressions` | Tổng lượt hiển thị bài của tác giả trên toàn mạng trước `t`. |
| | `author_ctr` | CTR có làm trơn tổng thể của tác giả trước `t`. |
| **Chủ đề (`topic`)** | `viewer_topic_share` | Tỉ trọng click trước đây của người xem rơi vào chủ đề của bài (có làm trơn). |
| | `viewer_topic_ctr` | CTR có làm trơn của người xem trên chủ đề của bài. |
| **Độ phổ biến bài (`popularity`)** | `post_impressions` | Tổng số lượt hiển thị của bài trước `t`. |
| | `post_clicks` | Tổng số lượt click của bài trước `t`. |
| | `post_likes` | Tổng số lượt like của bài trước `t`. |
| | `post_comments` | Tổng số lượt bình luận của bài trước `t`. |
| | `post_ctr` | CTR có làm trơn của bài trước `t`. |
| **Độ mới (`freshness`)** | `post_age_h` | Tuổi bài tính bằng giờ tại thời điểm xếp hạng `(t - created_at) / 3600`. |
| **Hoạt động người xem (`viewer_activity`)** | `viewer_impressions` | Tổng số lượt hiển thị người xem đã thấy trước `t`. |
| | `viewer_clicks` | Tổng số lượt click người xem đã thực hiện trước `t`. |
| | `viewer_ctr` | CTR có làm trơn tổng thể của người xem trước `t`. |

---

## 5. Các hệ thống được so sánh

1. `random`: xếp ngẫu nhiên có seed cố định (mốc sàn).
2. `newest`: xếp theo bài mới nhất (`-post_age_h`).
3. `popular`: xếp theo độ phổ biến hiện tại của bài (`post_ctr`).
4. `heuristic`: tổng có trọng số cố định đã duyệt trước khi chạy (độ mới, `log(1 + post_clicks)`, bạn bè, `viewer_topic_share`, `viewer_author_ctr`).
5. `lambdamart`: mô hình LightGBM LambdaMART học từ 21 feature quan sát được, chọn siêu tham số theo `NDCG@10` trên tập `val`.
6. `lambdamart_diverse`: dùng điểm LambdaMART kết hợp trần đa dạng (`max_per_author`, `max_per_topic` khai báo trước trong `configs/newsfeed.yaml: serving_eval`, kèm backfill nếu thiếu bài).
7. `oracle_reference` (*trần tham chiếu, không phải hệ thống triển khai*): xếp theo điểm thật từ biến ẩn trong `latent/`, chỉ dùng trong script đánh giá để đo khoảng cách còn lại tới mức trần trên dữ liệu mô phỏng.

---

## 6. Đánh giá offline và đánh giá kịch bản phục vụ

### 6.1. Đánh giá offline (xếp lại 10 bài đã hiển thị trong log — MÔ PHỎNG)

Đánh giá offline đo `NDCG@10` và `MRR` trên các phiên trong tập `test`, lặp qua nhiều seed thế giới mô phỏng (`scripts/eval_newsfeed.py --robustness`), kèm kiểm định bootstrap theo phiên và ablation từng nhóm feature:

| Hệ thống (MÔ PHỎNG, trung bình qua nhiều seed) | NDCG@10 (mean) | NDCG@10 (sd) | MRR (mean) | MRR (sd) |
|---|---:|---:|---:|---:|
| `random` | {{simulated/newsfeed_robustness|summary.systems.random.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.random.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.random.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.random.mrr.sd}} |
| `newest` | {{simulated/newsfeed_robustness|summary.systems.newest.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.newest.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.newest.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.newest.mrr.sd}} |
| `popular` | {{simulated/newsfeed_robustness|summary.systems.popular.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.popular.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.popular.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.popular.mrr.sd}} |
| `heuristic` | {{simulated/newsfeed_robustness|summary.systems.heuristic.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.heuristic.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.heuristic.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.heuristic.mrr.sd}} |
| `lambdamart` | {{simulated/newsfeed_robustness|summary.systems.lambdamart.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.lambdamart.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.lambdamart.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.lambdamart.mrr.sd}} |
| `oracle_reference` | {{simulated/newsfeed_robustness|summary.systems.oracle_reference.ndcg@10.mean}} | {{simulated/newsfeed_robustness|summary.systems.oracle_reference.ndcg@10.sd}} | {{simulated/newsfeed_robustness|summary.systems.oracle_reference.mrr.mean}} | {{simulated/newsfeed_robustness|summary.systems.oracle_reference.mrr.sd}} |

- Chênh lệch `lambdamart - best_baseline` (offline, MÔ PHỎNG): {{simulated/newsfeed_robustness|summary.lambdamart_minus_best.mean}} (dương ở {{simulated/newsfeed_robustness|summary.lambdamart_minus_best.seeds_positive|d}} / {{simulated/newsfeed_robustness|summary.n_seeds|d}} seed).
- Đóng góp nhóm feature (ablation, MÔ PHỎNG): `topic` = {{simulated/newsfeed_robustness|summary.ablation.topic.mean}}, `friendship` = {{simulated/newsfeed_robustness|summary.ablation.friendship.mean}}, `author_history` = {{simulated/newsfeed_robustness|summary.ablation.author_history.mean}}, `popularity` = {{simulated/newsfeed_robustness|summary.ablation.popularity.mean}}, `freshness` = {{simulated/newsfeed_robustness|summary.ablation.freshness.mean}}, `viewer_activity` = {{simulated/newsfeed_robustness|summary.ablation.viewer_activity.mean}}.

### 6.2. Đánh giá đúng kịch bản phục vụ (chọn top-k từ toàn bộ ứng viên — MÔ PHỎNG)

Đánh giá offline chỉ xếp lại 10 bài đã hiển thị sẵn trong log. Để đo sát tình huống phục vụ thực tế, `scripts/eval_newsfeed_serving.py` lấy đúng toàn bộ ứng viên mà `RecommendationService` sinh tại mốc `as_of` cho từng người dùng (số user đánh giá: {{simulated/newsfeed_serving|n_users_evaluated|d}}, trung bình {{simulated/newsfeed_serving|mean_candidates_per_user|f2}} ứng viên/user), rồi chọn top-{{simulated/newsfeed_serving|k|d}}.

> **Lưu ý chỉ số:** Cột *Mức hấp dẫn mô phỏng* là trung bình `sigmoid(oracle_scores)` trên top-k — tức **mức hấp dẫn thật theo bộ mô phỏng**, **không phải CTR thật**.

| Hệ thống (MÔ PHỎNG, kịch bản phục vụ) | Mức hấp dẫn mô phỏng | Tác giả khác nhau | Chủ đề khác nhau | Tỉ lệ bài bạn bè | Tuổi bài TB (giờ) |
|---|---:|---:|---:|---:|---:|
| `random` | {{simulated/newsfeed_serving|systems.random.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.random.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.random.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.random.friend_ratio}} | {{simulated/newsfeed_serving|systems.random.mean_post_age_h|f2}} |
| `newest` | {{simulated/newsfeed_serving|systems.newest.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.newest.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.newest.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.newest.friend_ratio}} | {{simulated/newsfeed_serving|systems.newest.mean_post_age_h|f2}} |
| `popular` | {{simulated/newsfeed_serving|systems.popular.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.popular.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.popular.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.popular.friend_ratio}} | {{simulated/newsfeed_serving|systems.popular.mean_post_age_h|f2}} |
| `heuristic` | {{simulated/newsfeed_serving|systems.heuristic.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.heuristic.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.heuristic.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.heuristic.friend_ratio}} | {{simulated/newsfeed_serving|systems.heuristic.mean_post_age_h|f2}} |
| `lambdamart` | {{simulated/newsfeed_serving|systems.lambdamart.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.lambdamart.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.lambdamart.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.lambdamart.friend_ratio}} | {{simulated/newsfeed_serving|systems.lambdamart.mean_post_age_h|f2}} |
| `lambdamart_diverse` | {{simulated/newsfeed_serving|systems.lambdamart_diverse.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.lambdamart_diverse.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.lambdamart_diverse.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.lambdamart_diverse.friend_ratio}} | {{simulated/newsfeed_serving|systems.lambdamart_diverse.mean_post_age_h|f2}} |
| `oracle_reference` | {{simulated/newsfeed_serving|systems.oracle_reference.mean_simulated_attractiveness}} | {{simulated/newsfeed_serving|systems.oracle_reference.distinct_authors|f2}} | {{simulated/newsfeed_serving|systems.oracle_reference.distinct_topics|f2}} | {{simulated/newsfeed_serving|systems.oracle_reference.friend_ratio}} | {{simulated/newsfeed_serving|systems.oracle_reference.mean_post_age_h|f2}} |

- Baseline tốt nhất trong kịch bản phục vụ: `{{simulated/newsfeed_serving|best_baseline|s}}`.
- Chênh lệch `lambdamart - best_baseline` (bootstrap ghép cặp theo người dùng): trung bình {{simulated/newsfeed_serving|lambdamart_minus_best_baseline.mean}}, khoảng tin cậy [{{simulated/newsfeed_serving|lambdamart_minus_best_baseline.ci_low}}, {{simulated/newsfeed_serving|lambdamart_minus_best_baseline.ci_high}}].
- Độ trễ `/rank` trên máy cục bộ (tải tuần tự, MÔ PHỎNG): p50 = {{simulated/latency_rank_local|latency_ms.p50|ms}} ms, p95 = {{simulated/latency_rank_local|latency_ms.p95|ms}} ms, p99 = {{simulated/latency_rank_local|latency_ms.p99|ms}} ms.

*(Người viết báo cáo đối chiếu các ô số liệu trên sau khi chạy `python tasks.py results` và `python tasks.py report` để rút nhận định phù hợp; không suy diễn vượt quá số liệu thực có.)*

---

## 7. Cơ chế chống rò rỉ dữ liệu

- **Feature đúng thời điểm (*point-in-time*):** `FeatureState` chỉ nạp sự kiện có `at < t` và lượt hiển thị có `shown_at < t`; cả offline (`build_features`) và online (`RecommendationService`) dùng chung đúng một lớp `FeatureState`.
- **Chia tập theo thời gian + vùng đệm (*embargo*):** `train < val < test` theo `shown_at`, bỏ giai đoạn `warmup_days` đầu kỳ và chừa vùng đệm `label_window_s` trước mỗi ranh giới để nhãn của tập trước không nhìn sang tập sau.
- **Cách ly biến ẩn (`latent/`):** các bảng quan sát không chứa biến ẩn; có test kiểm tra AST đảm bảo chỉ các script đánh giá (`scripts/eval_newsfeed.py`, `scripts/eval_newsfeed_serving.py`) mới được import `src.newsfeed.oracle`, tuyệt đối cấm `services/` và `src/`.
- **Chống rò rỉ thứ tự hiển thị (`position`):** `position` không nằm trong 21 feature, và thứ tự dòng trong mỗi phiên được xáo cố định theo seed trước khi đưa vào LightGBM để tránh phá hòa theo thứ tự hiển thị cũ.
- **Đóng băng cấu hình đánh giá:** hash `evaluation.approved_sha256` khóa các mục `sim`, `behaviour`, `features`, `metrics`, `heuristic` trước khi chạy đánh giá.

---

## 8. Service và API

Service chạy cục bộ qua `python tasks.py serve-rec` (mặc định `http://127.0.0.1:8100`).

### `GET /health`
Trả về trạng thái service, trạng thái mô hình (`ok` hoặc `degraded`), cờ `simulated: true`, và mốc nạp lịch sử `as_of`.

### `POST /rank`

Ví dụ request (kèm giải thích và trần đa dạng):
```json
{
  "user_id": 0,
  "limit": 5,
  "explain": true,
  "max_per_author": 2,
  "max_per_topic": 4,
  "ranker": "model",
  "candidates": [
    {"post_id": 101, "moderation_action": null},
    {"post_id": 102, "moderation_action": "DEMOTE"},
    {"post_id": 103, "moderation_action": "REMOVE"}
  ]
}
```

Ví dụ cấu trúc response:
```json
{
  "user_id": 0,
  "degraded": false,
  "cached": false,
  "as_of": 2419200,
  "simulated": true,
  "n_removed_by_moderation": 1,
  "items": [
    {
      "post_id": 101,
      "score": 0.4123,
      "demoted": false,
      "reasons": [
        {"group": "topic", "contribution": 0.35},
        {"group": "freshness", "contribution": 0.12},
        {"group": "friendship", "contribution": 0.08}
      ],
      "facts": {
        "is_friend": true,
        "post_age_h": 3.5,
        "topic": 4,
        "author_id": 17,
        "post_clicks": 2
      }
    }
  ]
}
```

- `explain=true`: thêm `reasons` (tối đa 3 nhóm feature có `|contribution|` lớn nhất từ `pred_contrib=True`, bỏ cột bias) và `facts` quan sát được. Khi `degraded=true` hoặc `ranker="newest"`, `reasons` trả về `[]`.
- `max_per_author`, `max_per_topic`: mặc định `null` (tắt, lấy từ `configs/recommendation.yaml: diversity`). Khi bật, bài vượt trần được hoãn sang cuối; nếu thiếu `limit` bài sẽ bổ sung từ danh sách hoãn để feed không bị ngắn đi.
- `ranker`: `"model"` (mặc định) hoặc `"newest"` (xếp theo thời gian mới nhất ở phía server để so sánh trực tiếp).
- Cache có TTL và phân biệt theo đầy đủ tham số (`user_id`, `now`, `limit`, `explain`, `max_per_author`, `max_per_topic`, `ranker`, `candidates`).

---

## 9. Kết nối với hệ thống kiểm duyệt (Moderation)

- Mỗi ứng viên gửi lên `/rank` có thể kèm `moderation_action` từ hệ thống kiểm duyệt (`ALLOW`, `DEMOTE`, `REVIEW`, `REMOVE`).
- `REMOVE` và `REVIEW` thuộc `exclude_actions`: bị loại hoàn toàn trước khi chấm điểm và **không bao giờ** quay lại kể cả khi bật backfill đa dạng; số bài bị loại được báo ở `n_removed_by_moderation`.
- `DEMOTE` thuộc `demote_actions`: bị trừ `demote_penalty` vào điểm LambdaMART; ở chế độ xếp theo thời gian (`degraded` hoặc `ranker="newest"`), bài bị `DEMOTE` luôn xếp sau mọi bài bình thường.
- Trong giao diện demo (`services/newsfeed_ui/app.py`), người dùng có thể thử đặt hành động trực tiếp lên một bài trong feed hoặc nhập văn bản mẫu để gọi `POST /moderate` của Moderation Service (mặc định `http://127.0.0.1:8000`) lấy hành động thật; nếu Moderation Service chưa bật, giao diện báo lỗi rõ ràng và không bị sập.

---

## 10. Hạn chế

1. **Dữ liệu mô phỏng:** toàn bộ kết quả phản ánh giả định của bộ sinh, không chứng minh cải thiện CTR hay mức độ hài lòng trên người dùng thật.
2. **Đồ thị bạn bè tĩnh:** quan hệ bạn bè trong bộ mô phỏng không có mốc thời gian kết bạn.
3. **Chỉ số kịch bản phục vụ là mức hấp dẫn mô phỏng:** `sigmoid(oracle_scores)` chỉ đo trên công thức sinh dữ liệu, không thay thế A/B test thực tế.
4. **Độ trễ mới đo tải tuần tự:** chưa kiểm thử tải đồng thời cao hoặc phân tán nhiều worker.
5. **Chưa có danh mục nội dung/tên thật:** `facts` chỉ hiển thị mã số `author_id`, `topic` để tránh bịa đặt thông tin.

---

## 11. Câu hỏi bảo vệ thường gặp và gợi ý trả lời

1. **Vì sao không dùng dữ liệu mạng xã hội thật cho phần newsfeed?**
   *Gợi ý:* Không có tập dữ liệu công khai vừa có đồ thị bạn bè, vừa có chuỗi thời gian hiển thị/tương tác hợp pháp trong phạm vi đồ án. Bộ sinh mô phỏng giúp kiểm chứng đầy đủ bài toán kỹ thuật (point-in-time feature, time split + embargo, ranking, diversity, moderation integration, serving eval) và gắn nhãn rõ "DỮ LIỆU MÔ PHỎNG" ở mọi tầng.
2. **Làm sao đảm bảo mô hình không gian lận bằng biến ẩn hay dữ liệu tương lai?**
   *Gợi ý:* Biến ẩn tách riêng vào thư mục `latent/`, có test kiểm tra AST cấm `src/` và `services/` import `oracle`; feature chỉ nạp sự kiện có thời điểm `< t` qua cùng một lớp `FeatureState`; tập chia theo thời gian có `warmup` và `embargo` bằng `label_window_s`.
3. **Đánh giá offline và đánh giá kịch bản phục vụ khác nhau ở đâu?**
   *Gợi ý:* Offline chỉ xếp lại 10 bài đã được ghi log trong quá khứ (chịu ảnh hưởng của chính sách ghi log cũ). Đánh giá kịch bản phục vụ lấy đúng toàn bộ ứng viên mà `RecommendationService` sinh tại `as_of` để chọn top-10, nên đo được cả sự đánh đổi giữa mức hấp dẫn mô phỏng và độ đa dạng khi bật `max_per_author`/`max_per_topic`.
4. **Nếu bài bị `REMOVE` hoặc `REVIEW`, bật đa dạng hóa có kéo bài đó quay lại khi thiếu ứng viên không?**
   *Gợi ý:* Không. `exclude_actions` lọc bỏ bài trước khi chấm điểm và trước khi đưa vào thuật toán trần đa dạng, nên bài bị loại không bao giờ nằm trong danh sách hoãn (`deferred`).
5. **Nếu mô hình LightGBM bị lỗi hoặc thiếu file thì service xử lý thế nào?**
   *Gợi ý:* Service tự chuyển sang chế độ `degraded=true`, xếp theo bài mới nhất, giữ nguyên lọc `REMOVE`/`REVIEW` và đẩy `DEMOTE` xuống cuối, đồng thời trả `reasons=[]` thay vì bịa giải thích.

---

## 12. Cách chạy demo

1. Đảm bảo đã cài thư viện và có dữ liệu + mô hình mô phỏng:
   ```
   python tasks.py install --service --ui --newsfeed
   python scripts/build_newsfeed_data.py
   python scripts/build_newsfeed_features.py
   python scripts/eval_newsfeed.py
   ```
2. Khởi chạy Recommendation Service (cổng 8100):
   ```
   python tasks.py serve-rec
   ```
3. (Tùy chọn) Khởi chạy Moderation Service (cổng 8000) để thử gọi `/moderate` thật từ giao diện:
   ```
   python tasks.py serve
   ```
4. Mở giao diện demo bảng tin (chỉ máy cục bộ `127.0.0.1`, mặc định cổng 8502):
   ```
   python tasks.py ui-feed
   ```
5. Tạo lại toàn bộ báo cáo từ `results/` (sinh `results/report/newsfeed.md`):
   ```
   python tasks.py report
   ```
