# Newsfeed - kết quả trên dữ liệu MÔ PHỎNG

Không nói gì về người dùng thật. Xem docs/data_cards/newsfeed_sim.md.
Seed bộ sinh: 42. Mã: 5ce4f8e. Cấu hình đóng băng: 895eddfd8544.
Baseline tốt nhất chọn trên val: heuristic.
oracle_reference không phải hệ thống: nó đọc biến ẩn của bộ sinh, chỉ là trần tham chiếu.

## MÔ PHỎNG - val (phiên có click: 2305; bị loại: 1005)

| Hệ thống | ndcg@10 | mrr | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|---|
| random | 0.5227 | 0.3856 | 0.1097 | 0.3089 | 0.5021 |
| newest | 0.5404 | 0.4087 | 0.1157 | 0.3507 | 0.5513 |
| popular | 0.5411 | 0.4119 | 0.1289 | 0.3370 | 0.5331 |
| friends_first | 0.5661 | 0.4439 | 0.1316 | 0.4056 | 0.6233 |
| heuristic | 0.6002 | 0.4942 | 0.1791 | 0.4473 | 0.6606 |
| lambdamart | 0.6120 | 0.5099 | 0.1896 | 0.4749 | 0.6815 |
| oracle_reference | 0.6490 | 0.5555 | 0.2196 | 0.5490 | 0.7585 |

## MÔ PHỎNG - test (phiên có click: 2372; bị loại: 905)

| Hệ thống | ndcg@10 | mrr | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|---|
| random | 0.5194 | 0.3755 | 0.1031 | 0.3089 | 0.5142 |
| newest | 0.5409 | 0.4093 | 0.1230 | 0.3469 | 0.5543 |
| popular | 0.5335 | 0.4011 | 0.1201 | 0.3307 | 0.5215 |
| friends_first | 0.5676 | 0.4450 | 0.1424 | 0.3937 | 0.6350 |
| heuristic | 0.5991 | 0.4915 | 0.1735 | 0.4567 | 0.6706 |
| lambdamart | 0.6202 | 0.5193 | 0.1983 | 0.4896 | 0.7040 |
| oracle_reference | 0.6631 | 0.5789 | 0.2443 | 0.5621 | 0.7591 |
