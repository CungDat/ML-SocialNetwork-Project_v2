# Đánh giá kịch bản phục vụ newsfeed (DỮ LIỆU MÔ PHỎNG)

> **Lưu ý:** Kết quả dưới đây đo trên **dữ liệu MÔ PHỎNG** (`synthetic=true`). Cột *Mức hấp dẫn mô phỏng* là trung bình `sigmoid(oracle_scores)` (mức hấp dẫn thật theo bộ mô phỏng), **không phải CTR thật**.

- Commit: `0d48af5` | `as_of`: `2419234` | Top-10 | Số user đánh giá: **1000** (trung bình **837.3** ứng viên/user).
- Trần đa dạng (`lambdamart_diverse`): `max_per_author=2`, `max_per_topic=4`.

| Hệ thống | Mức hấp dẫn mô phỏng | Tác giả khác nhau | Chủ đề khác nhau | Tỉ lệ bài bạn bè | Tuổi bài TB (giờ) |
|---|---:|---:|---:|---:|---:|
| `random` | 0.2143 | 9.88 | 6.99 | 0.017 | 23.49 |
| `newest` | 0.2740 | 10.00 | 7.00 | 0.018 | 0.32 |
| `popular` | 0.3756 | 10.00 | 6.95 | 0.013 | 41.58 |
| `heuristic` | 0.4853 | 8.78 | 4.23 | 0.458 | 7.45 |
| `lambdamart` | 0.5754 | 9.34 | 2.17 | 0.241 | 23.75 |
| `lambdamart_diverse` | 0.5087 | 9.65 | 4.66 | 0.223 | 24.71 |
| `oracle_reference` | 0.7935 | 9.32 | 2.58 | 0.144 | 19.67 |

- Chênh lệch `lambdamart - heuristic` (bootstrap theo user, 95% CI, n=1000): **+0.0901** [+0.0842, +0.0963].
