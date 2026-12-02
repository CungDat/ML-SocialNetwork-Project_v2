# Newsfeed - độ tin cậy trên dữ liệu MÔ PHỎNG

Không nói gì về người dùng thật. Xem docs/data_cards/newsfeed_sim.md.
Mã: 1e87813. Cấu hình đóng băng: 895eddfd8544. Số seed: 5. oracle_reference chỉ là trần tham chiếu.

## MÔ PHỎNG - test, trung bình ± độ lệch chuẩn qua 5 seed

| Hệ thống | ndcg@10 | mrr | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|---|
| random | 0.5147 ± 0.0044 | 0.3713 ± 0.0059 | 0.0987 ± 0.0034 | 0.3004 ± 0.0114 | 0.5031 ± 0.0081 |
| newest | 0.5477 ± 0.0049 | 0.4192 ± 0.0069 | 0.1293 ± 0.0052 | 0.3627 ± 0.0134 | 0.5638 ± 0.0133 |
| popular | 0.5308 ± 0.0044 | 0.3984 ± 0.0070 | 0.1174 ± 0.0040 | 0.3239 ± 0.0089 | 0.5218 ± 0.0108 |
| friends_first | 0.5760 ± 0.0057 | 0.4566 ± 0.0080 | 0.1540 ± 0.0091 | 0.4126 ± 0.0128 | 0.6383 ± 0.0043 |
| heuristic | 0.6075 ± 0.0068 | 0.5025 ± 0.0091 | 0.1882 ± 0.0125 | 0.4665 ± 0.0089 | 0.6716 ± 0.0074 |
| lambdamart | 0.6181 ± 0.0054 | 0.5167 ± 0.0081 | 0.1959 ± 0.0117 | 0.4843 ± 0.0077 | 0.6991 ± 0.0057 |
| oracle_reference | 0.6622 ± 0.0041 | 0.5767 ± 0.0064 | 0.2431 ± 0.0048 | 0.5610 ± 0.0055 | 0.7632 ± 0.0103 |

## MÔ PHỎNG - LambdaMART trừ baseline tốt nhất (ndcg@10, test)

| Seed | baseline (chọn trên val) | chênh lệch | khoảng 95% theo phiên |
|---|---|---|---|
| 42 | heuristic | +0.0211 | [+0.0135, +0.0289] |
| 43 | heuristic | +0.0113 | [+0.0041, +0.0189] |
| 44 | heuristic | -0.0007 | [-0.0091, +0.0072] |
| 45 | heuristic | +0.0123 | [+0.0046, +0.0199] |
| 46 | heuristic | +0.0090 | [+0.0016, +0.0162] |

Trung bình +0.0106 ± 0.0078; dương ở 4/5 seed; khoảng nằm hẳn trên 0 ở 4/5 seed.

## MÔ PHỎNG - ablation: đóng góp của từng nhóm feature (ndcg@10 đủ trừ khi bỏ nhóm, test)

| Nhóm bỏ đi | đóng góp trung bình ± sd | seed dương | seed có khoảng trên 0 |
|---|---|---|---|
| topic | +0.0289 ± 0.0057 | 5/5 | 5/5 |
| popularity | +0.0082 ± 0.0059 | 5/5 | 2/5 |
| freshness | +0.0014 ± 0.0031 | 3/5 | 0/5 |
| friendship | +0.0010 ± 0.0040 | 3/5 | 1/5 |
| viewer_activity | -0.0003 ± 0.0031 | 2/5 | 0/5 |
| author_history | -0.0007 ± 0.0030 | 3/5 | 0/5 |

Nhóm feature trùng thông tin có thể bù cho nhau, nên đóng góp riêng không cộng lại thành tổng.
