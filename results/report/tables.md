# Bảng số liệu cho báo cáo (tự sinh bởi scripts/build_report.py, không sửa tay)

## Phân loại trên test ViHOS

| Mô hình | n | Accuracy | Macro-F1 | Precision độc hại | Recall độc hại | PR-AUC | ECE |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 1633 | 0.8653 | 0.8652 | 0.8651 | 0.8586 | 0.9401 | 0.0807 |
| PhoBERT (1 seed) | 1633 | 0.8788 | 0.8786 | 0.8858 | 0.8636 | 0.9541 | 0.0287 |

Nguồn: `tfidf_vihos_test.json` (commit 4844f70); `phobert_vihos_test.json` (commit 788ae60)

## Hiệu chỉnh xác suất (test ViHOS)

| Mô hình | Hiệu chỉnh | T | NLL | Brier | ECE (lớp dương) |
|---|---|---|---|---|---|
| tfidf | trước | 0.5468 | 0.3525 | 0.1063 | 0.0808 |
| tfidf | sau | 0.5468 | 0.3225 | 0.0982 | 0.0220 |
| phobert | trước | 1.1735 | 0.2921 | 0.0888 | 0.0297 |
| phobert | sau | 1.1735 | 0.2891 | 0.0876 | 0.0211 |

Nguồn: `calibration_tfidf_vihos.json` (commit 4844f70); `calibration_phobert_vihos.json` (commit 788ae60)

## Độ bền trước né tránh

| Biến đổi | Recall thô | Recall sau chuẩn hóa |
|---|---|---|
| (gốc) | 0.8586 | 0.8573 |
| elongate | 0.7297 | 0.8573 |
| dot_sep | 0.7159 | 0.7559 |
| space_sep | 0.7259 | 0.7409 |
| hyphen_sep | 0.6658 | 0.7635 |
| leet | 0.8023 | 0.8511 |
| zero_width | 0.7509 | 0.8573 |
| case_mix | 0.8586 | 0.8586 |
| accent_strip | 0.8611 | 0.8623 |
| inner_punct | 0.8060 | 0.8611 |
| homoglyph | 0.7997 | 0.8573 |
| fullwidth | 0.6108 | 0.8573 |
| concat | 0.6070 | 0.6145 |

Nguồn: `adversarial_models_vihos.json` (commit 4844f70)

## Độ trễ kiểm duyệt (tải tuần tự)

| Đích | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|
| /moderate PhoBERT, máy cục bộ | 1633 | 80.2366 | 127.6664 | 309.0806 | 1206.5755 |
| /moderate TF-IDF, máy cục bộ | 1633 | 21.7142 | 41.5028 | 104.5278 | 2360.0963 |
| /moderate TF-IDF, Docker | 1633 | 22.0471 | 28.7990 | 33.7361 | 44.9542 |

Nguồn: `latency_service_local_phobert.json` (commit 847b61e); `latency_service_local.json` (commit 4cefeaf); `latency_service_docker.json` (commit 4cefeaf)

## MÔ PHỎNG - newsfeed, 5 seed

| Hệ thống | ndcg@10 | sd | MRR | sd |
|---|---|---|---|---|
| random | 0.5147 | 0.0044 | 0.3713 | 0.0059 |
| newest | 0.5477 | 0.0049 | 0.4192 | 0.0069 |
| popular | 0.5308 | 0.0044 | 0.3984 | 0.0070 |
| friends_first | 0.5760 | 0.0057 | 0.4566 | 0.0080 |
| heuristic | 0.6075 | 0.0068 | 0.5025 | 0.0091 |
| lambdamart | 0.6181 | 0.0054 | 0.5167 | 0.0081 |
| oracle_reference | 0.6622 | 0.0041 | 0.5767 | 0.0064 |

Nguồn: `simulated/newsfeed_robustness.json` (commit 4844f70)

## MÔ PHỎNG - ablation newsfeed

| Nhóm bỏ đi | đóng góp | sd | seed dương | seed có khoảng trên 0 |
|---|---|---|---|---|
| topic | 0.0289 | 0.0057 | 5 | 5 |
| popularity | 0.0082 | 0.0059 | 5 | 2 |
| freshness | 0.0014 | 0.0031 | 3 | 0 |
| friendship | 0.0010 | 0.0040 | 3 | 1 |
| viewer_activity | -0.0003 | 0.0031 | 2 | 0 |
| author_history | -0.0007 | 0.0030 | 3 | 0 |

## MÔ PHỎNG - độ trễ /rank (tải tuần tự)

| Đích | n | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|
| máy cục bộ | 1000 | 25.2319 | 28.2653 | 29.8607 |
| Docker | 1000 | 16.5433 | 21.5656 | 26.6249 |

Nguồn: `simulated/latency_rank_local.json` (commit 847b61e); `simulated/latency_rank_docker.json` (commit eca3a19)
