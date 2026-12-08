# Data card: newsfeed MÔ PHỎNG

**Toàn bộ dữ liệu này là tổng hợp.** Không mô tả người dùng thật, không ước lượng từ dữ liệu thật. Số liệu từ nó chỉ được vào báo cáo theo ngoại lệ ở docs/QUY_TAC_DU_AN.md quy tắc 2: thư mục kết quả mô phỏng riêng, gắn nhãn "MÔ PHỎNG".

## Sinh và nơi lưu
`python scripts/build_newsfeed_data.py` (tham số `configs/newsfeed.yaml`, seed `configs/base.yaml`).
Lưu tại `data/_synthetic_do_not_report/newsfeed/` (git-ignore); thống kê ở `results/smoke/`.

## Bảng quan sát (được dùng làm feature)
| Bảng | Cột |
|---|---|
| users | user_id |
| friendships | user_a < user_b (vô hướng) |
| posts | post_id, author_id, topic, created_at |
| impressions | impression_id, session_id, user_id, post_id, shown_at, position |
| events | impression_id, user_id, post_id, type (click/like/comment), at |

Thời gian là số giây từ mốc 0. Không có văn bản bài đăng.

## Biến ẩn (thư mục `latent/`, KHÔNG được dùng làm feature)
- `interest[u, chủ đề]` ∈ [0,1]: phân bố Dirichlet của người dùng, chia cho giá trị lớn nhất.
- `quality[bài]` ~ N(0,1).
- `tie[cặp bạn]` ~ U(0,1).
- Nhịp hoạt động của mỗi người (log-chuẩn) quyết định số phiên và số bài.

## Cơ chế
**Thế giới:** bạn bè chọn theo xác suất ∝ exp(homophily × cosine sở thích ẩn). Chủ đề bài lấy theo sở thích của tác giả.

**Hiển thị (không dùng biến ẩn):** mỗi phiên lấy bài chưa quá `max_post_age_h`, chưa từng thấy, không phải của mình; một phần `friend_share` ưu tiên bài của bạn, còn lại ngẫu nhiên; thứ tự ngẫu nhiên. Phiên bắt đầu sau một cửa sổ khởi động.

**Hành vi:**
```
logit = bias + w_interest*interest + w_quality*quality + w_tie*tie + w_friend*là_bạn
        + w_fresh*0.5^(tuổi_giờ/fresh_halflife_h) + N(0, noise_sd)
P(click)   = (vị_trí+1)^(-position_decay) * sigmoid(logit)
P(like|click)    = sigmoid(like_bias + w_like_quality*quality + w_like_interest*interest)
P(comment|click) = sigmoid(comment_bias + w_comment_tie*tie + w_comment_interest*interest)
```
Độ trễ click và phản ứng theo phân bố mũ.

## Feature (point-in-time)
`python scripts/build_newsfeed_features.py` ghi `train`, `val`, `test` vào thư mục `features/` cạnh dữ liệu. Danh sách feature: `FEATURES` trong `src/newsfeed/features.py`.
- Feature của lượt hiển thị tại t chỉ dùng sự kiện và lượt hiển thị trước t. Nhãn: phản ứng trong `label_window_s` sau t.
- Chia theo thời gian: khởi động (chỉ làm lịch sử), train, val, test; bỏ vùng đệm bằng cửa sổ nhãn trước mỗi mốc.
- `position` có trong bảng để phân tích nhưng không phải feature.
- Đồ thị bạn bè không có mốc thời gian nên coi như cố định suốt kỳ.
- Nhãn bị thiên lệch vị trí; chưa hiệu chỉnh (cân nhắc ở tuần 5).

## Chống vòng tròn (REVIEW F-27) và giới hạn của cách chống
- Mô hình xếp hạng chỉ thấy bảng quan sát; nó phải đoán biến ẩn qua lịch sử.
- Ba luồng ngẫu nhiên tách rời: đổi tham số hành vi không đổi lượt hiển thị.
- **Vẫn là vòng tròn ở mức thiết kế:** cấu trúc (chủ đề, bạn bè, độ mới) do chính nhóm đặt ra, nên mô hình thắng baseline chỉ chứng tỏ pipeline học lại được cấu trúc đó. Không suy ra hiệu quả trên người dùng thật.

## Hạn chế khác
- Phản ứng không phụ thuộc người khác đã phản ứng (không có hiệu ứng đám đông).
- Sở thích không đổi theo thời gian; không có người dùng mới hay rời đi.
- Chủ đề của bài coi như biết chính xác.
- Không có nội dung độc hại hay điểm kiểm duyệt (để tuần 5).
- Feed ngẫu nhiên không giống feed đã được xếp hạng của một nền tảng thật.
