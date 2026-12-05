# Spec Sprint 5 - Newsfeed: xếp hạng và Recommendation Service

Trạng thái (2026-12-02): **đã duyệt** với các đề xuất ở mục 10 (câu 2-5, 8). Còn chờ người: câu 6 và 7 (phải xong trước lần đánh giá thật đầu tiên); câu 1 hỏi lại ở slice 5.2.

**Mọi kết quả đánh giá trong sprint này là trên dữ liệu MÔ PHỎNG.** Chúng chỉ chứng tỏ pipeline học lại được cấu trúc do nhóm đặt ra, không nói gì về người dùng thật (`docs/data_cards/newsfeed_sim.md`).

## 1. Mục tiêu
Xong khi: có bảng LambdaMART so với baseline không học, kèm ablation; endpoint xếp hạng chạy được. Theo kế hoạch tuần 5 là 14-20/12; đang sớm hơn.

## 2. Bài toán đánh giá
- Mỗi **phiên** (tối đa `feed_size` bài đã hiển thị) là một nhóm; mô hình **xếp lại** đúng những bài đó. Bài không được hiển thị không có nhãn nên không đưa vào đánh giá.
- Nhãn chính: click. Chỉ số chính: **NDCG@10**. Phụ: MRR, Recall@1/3/5 (Recall@10 vô nghĩa khi phiên chỉ có 10 bài).
- Phiên không có click bị loại khỏi các chỉ số trên; ghi số phiên bị loại.
- Chia theo thời gian như slice 4.5. Chọn tham số trên val; **test chỉ dùng để báo cáo**.
- Thứ tự hiển thị trong dữ liệu là ngẫu nhiên nên thiên lệch vị trí chỉ là nhiễu; không hiệu chỉnh IPS, ghi rõ.

## 3. Khai báo trước khi chạy
Để không chỉnh bộ sinh cho mô hình đẹp: **đóng băng** mục `sim`, `behaviour`, `features` của `configs/newsfeed.yaml` trước lần đánh giá đầu; kết quả ghi hash cấu hình. Nếu sau đó đổi, báo cáo cả hai lần chạy.

## 4. Hệ thống so sánh
| Hệ thống | Cách xếp |
|---|---|
| ngẫu nhiên | mức sàn |
| mới nhất | `post_age_h` tăng dần |
| phổ biến | số click bài đã nhận |
| bạn trước | bài của bạn trước, rồi mới nhất |
| heuristic | tổng có trọng số vài feature; trọng số đặt trong cấu hình **trước** khi xem kết quả |
| LambdaMART | LightGBM trên các feature của slice 4.5 |
| trần tham chiếu | xếp theo xác suất thật tính từ biến ẩn; **chỉ để đọc khoảng cách**, không phải hệ thống |

Trần tham chiếu là chỗ duy nhất được đọc `latent/`, nằm trong một module đánh giá riêng; mô hình và service không import module đó (có test).

## 5. Độ không chắc chắn và ablation
- Khoảng tin cậy bootstrap theo **phiên** cho chênh lệch so với baseline tốt nhất (chọn trên val).
- Lặp trên nhiều seed của bộ sinh; báo trung bình và độ lệch. Một seed không đủ để kết luận.
- Ablation: bỏ lần lượt từng nhóm feature (quan hệ bạn bè; lịch sử với tác giả; chủ đề; độ phổ biến; độ mới), nhóm khai báo trong cấu hình.

## 6. Ghi kết quả (thực hiện phương án A)
- `write_report` ghi vào `results/simulated/` chỉ khi: `synthetic=True`, dataset thuộc danh sách `simulation_datasets` trong cấu hình, và mã đã commit. Dataset khác xin ghi vào đó → lỗi.
- Meta luôn có nhãn "MÔ PHỎNG" và seed bộ sinh; `reportable` vẫn `false` để bảng moderation không bao giờ nhặt.
- Bảng newsfeed là một file riêng trong thư mục đó, nhãn "MÔ PHỎNG" ở tiêu đề **từng bảng**.
- `python tasks.py results` thêm bước newsfeed.

## 7. Recommendation Service
- `POST /rank`: vào `user_id`, thời điểm, danh sách bài ứng viên (tùy chọn kèm hành động kiểm duyệt của từng bài); ra danh sách đã xếp và `degraded`.
- Service nạp bảng quan sát vào bộ nhớ và tính feature **bằng cùng mã** với offline (tách bộ đếm lịch sử trong `features.py` thành lớp dùng chung). Test đồng nhất: feature online bằng feature offline tại cùng thời điểm.
- Cache trong bộ nhớ có thời hạn. **Không dùng Redis** (đề xuất cắt, như với hàng đợi ở Sprint 3).
- Fallback: mô hình lỗi hoặc không nạp được → xếp theo mới nhất, `degraded=true`.
- Tín hiệu kiểm duyệt: `REMOVE`/`REVIEW` loại khỏi feed; `DEMOTE` trừ điểm theo cấu hình; `LABEL`/`ALLOW` giữ nguyên. **Không đo được tác động** vì dữ liệu mô phỏng không có nội dung độc hại; chỉ test hành vi.
- Chỉ mở ở máy cục bộ; không xác thực.

## 8. Test hàng rào
- NDCG, MRR, Recall khớp tính tay trên ví dụ nhỏ; xử lý hòa điểm xác định theo seed, không ưu ái thứ tự gốc.
- Đánh giá không đọc test khi chọn tham số; nhóm LightGBM đúng theo phiên.
- Feature đưa vào mô hình đúng danh sách `FEATURES`; không có `position`, nhãn, hay biến ẩn.
- Cùng seed cho cùng mô hình và cùng số.
- Đồng nhất feature online/offline; không thấy tương lai khi xếp tại thời điểm t.
- `write_report`: chỉ đúng điều kiện mới vào thư mục mô phỏng; bảng moderation không đổi.
- Service: fallback, quy tắc kiểm duyệt, hợp đồng request/response.

## 9. Slice
| Slice | Nội dung | Mức |
|---|---|---|
| 5.1 | ghi kết quả mô phỏng (mục 6), chỉ số xếp hạng, baseline | lõi |
| 5.2 | LambdaMART, chọn trên val, bảng so sánh, trần tham chiếu | lõi |
| 5.3 | ablation, nhiều seed, bootstrap | lõi |
| 5.4 | Recommendation Service, đồng nhất feature, fallback, tín hiệu kiểm duyệt | tiếp theo |
| 5.5 | đưa vào docker compose, đo độ trễ `/rank` | tùy chọn |

**5.1 xong (2026-12-02).** Người dùng duyệt cấu hình trước khi có số nào; lần chạy baseline đầu tiên (một seed): `results/simulated/newsfeed_baselines.json` và `results/simulated/newsfeed_comparison.md` (MÔ PHỎNG; không chép số vào tài liệu). Mã: ghi kết quả mô phỏng trong `src/moderation/evaluate.py`; `src/newsfeed/metrics.py`, `src/newsfeed/baselines.py`, `src/newsfeed/evaluate.py`, `scripts/eval_newsfeed.py`; test `tests/test_newsfeed_eval.py`. Đóng băng (mục 3) được thực thi: script từ chối chạy cho đến khi `evaluation.approved_sha256` trong `configs/newsfeed.yaml` khớp hash của bộ sinh, feature, chỉ số, heuristic và seed; đổi bất kỳ mục nào thì phải duyệt lại. Bước newsfeed trong `python tasks.py results` thêm ở 5.3, sau khi đã duyệt.

**5.2 mã (2026-12-02):** `src/newsfeed/ranker.py` (LambdaMART, lưới chọn theo NDCG trên val), `src/newsfeed/oracle.py` (trần tham chiếu; chỉ script đánh giá được import, có test), `scripts/eval_newsfeed.py` ghi một kết quả chung và lưu mô hình cạnh dữ liệu. Không tách script train riêng. Mục `ranker` không thuộc phần đóng băng.

**Lỗi đã sửa ở 5.2 (phải nêu trong báo cáo):** lần chạy đầu (mã `5adbe08`) đưa dòng vào LightGBM theo thứ tự hiển thị. LightGBM phá hòa theo thứ tự dòng nên vị trí lọt vào gradient và vào NDCG dùng để dừng sớm; dấu hiệu là mô hình dừng sau một vòng. Đã sửa bằng cách xáo trong phiên theo seed (có test). Kết quả lỗi được giữ để truy vết: `results/simulated/superseded_newsfeed_ranking_5adbe08.json`, **không dùng làm số liệu**. Lưu ý: số test của lần lỗi đã được nhìn thấy trước khi sửa; việc sửa dựa trên chẩn đoán train/val, không đổi cấu hình, lưới hay feature.

**5.2 xong (2026-12-02):** kết quả một seed sau khi sửa, từ mã `5ce4f8e`: `results/simulated/newsfeed_ranking.json` và `results/simulated/newsfeed_comparison.md` (MÔ PHỎNG). Chưa có khoảng tin cậy, ablation, nhiều seed (5.3).

**5.3 mã (2026-12-02):** `src/newsfeed/robustness.py`, `python scripts/eval_newsfeed.py --robustness`, mục `robustness` trong `configs/newsfeed.yaml` (seed 42-46, sáu nhóm ablation phủ hết feature: thêm nhóm hoạt động của người xem so với mục 5), test `tests/test_newsfeed_robustness.py`. `python tasks.py results` chạy cả các bước newsfeed khi mã sạch. Bootstrap theo phiên không tính tương quan giữa các phiên cùng người dùng.

**5.3 xong (2026-12-02):** kết quả 5 seed từ mã `1e87813`: `results/simulated/newsfeed_robustness.json` và `results/simulated/newsfeed_robustness.md` (MÔ PHỎNG). Khi viết báo cáo, dùng bảng nhiều seed này, không dùng riêng bảng một seed.

**5.4 xong, 5.5 viết mã (2026-12-03):** `services/recommendation/`, `configs/recommendation.yaml`, `python tasks.py serve-rec`, dịch vụ `recommendation` trong `docker-compose.yml` (profile `newsfeed`), `scripts/bench_rank.py`, test `tests/test_recommendation.py`. `FeatureState` trong `src/newsfeed/features.py` dùng chung cho offline và online; sau khi tách, bảng feature trùng từng bit với bản trước. Service nạp lịch sử đến mốc nạp và từ chối xếp hạng trước mốc đó; không cập nhật lịch sử khi đang chạy. Bài `DEMOTE` ở chế độ fallback xếp sau mọi bài thường. Hệ số trừ điểm là bản nháp.

**5.5 xong (2026-12-05):** đã build và chạy container `recommendation`; thứ tự xếp và điểm trùng service chạy trên máy ở 100 người dùng thử; độ trễ trong `results/simulated/latency_rank_docker.json` (MÔ PHỎNG).

File sẽ tạo:
```
src/newsfeed/{metrics.py, baselines.py, ranker.py, oracle.py, evaluate.py}
scripts/{eval_newsfeed.py, train_ranker.py}
services/recommendation/{app.py, service.py}
results/simulated/
requirements-newsfeed.txt
```

## 10. Cần bạn quyết định hoặc làm
| # | Câu hỏi | Đề xuất |
|---|---|---|
| 1 | Cài LightGBM bằng pip (tải vài MB) | cần bạn đồng ý, hỏi lại ở slice 5.2 |
| 2 | Bỏ Redis, dùng cache trong bộ nhớ | Có |
| 3 | Có trần tham chiếu đọc biến ẩn | Có, gắn nhãn rõ |
| 4 | Chỉ số chính NDCG@10 trên nhãn click | Có; like/comment chỉ báo phụ |
| 5 | Số seed bộ sinh | 5 |
| 6 | **Xem lại hệ số bộ sinh trong `configs/newsfeed.yaml` trước khi đóng băng** | việc tay, trước slice 5.1 chạy thật |
| 7 | Trọng số heuristic | tôi đề xuất bản nháp ở 5.1, bạn duyệt trước khi xem kết quả |
| 8 | MovieLens (dữ liệu thật, miền khác) | không làm; ghi là hướng phát triển |

## 11. Rủi ro
- LambdaMART thắng baseline gần như chắc chắn vì dữ liệu có cấu trúc do ta đặt; giá trị nằm ở quy trình, ablation và cách chống rò rỉ, không ở con số.
- Khoảng cách tới trần tham chiếu phụ thuộc mức nhiễu đã chọn.
- Việc moderation còn nợ (test vàng, ngưỡng, duyệt rule) quan trọng hơn newsfeed cho chất lượng đồ án; không nên để sprint này lấn.
