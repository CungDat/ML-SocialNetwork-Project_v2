# NHÁP chương thực nghiệm (AI soạn, tác giả phải đọc, sửa và chịu trách nhiệm)

> Số liệu được `python tasks.py report` điền từ `results/`; không sửa số trong file sinh ra. Nhận định là **bản nháp do AI viết** dựa trên số tại thời điểm soạn: nếu số đổi, đọc lại từng câu. Mục 1 đến 6 đo trên ViHOS; hiệu quả ngoài ViHOS xem mục test vàng (mục 8), và ở đó **cổng chất lượng không đạt**.

## 1. Dữ liệu và cách chia
ViHOS được gộp rồi chia lại: train 7619, val 1633, test 1633 câu. Nhãn câu suy từ span; đây là giả định của dự án. Tỉ lệ độc hại gần một nửa, không phải của một nền tảng thật.

## 2. Mô hình
| Mô hình | Accuracy | Macro-F1 | PR-AUC | ECE |
|---|---|---|---|---|
| TF-IDF + LR | 0.8653 | 0.8652 | 0.9401 | 0.0807 |
| PhoBERT (một seed) | 0.8788 | 0.8786 | 0.9541 | 0.0287 |

**Nhận định nháp.** PhoBERT cao hơn mô hình nền ở cả accuracy, Macro-F1 và PR-AUC trên cùng tập test. Mới có một lần train nên chưa nói được mức hơn này có bền qua các seed hay không. Service mặc định chấm bằng PhoBERT trên CPU (chậm hơn đáng kể); mô hình nền dùng trong Docker và vòng phản hồi.

**Hiệu chỉnh.** Temperature scaling fit trên val đưa ECE (theo lớp dương) của TF-IDF trên test từ 0.0808 xuống 0.0220, không đổi thứ tự xếp hạng.

## 3. Ngưỡng
Chưa có test vàng, nên ngưỡng của nhãn độc hại mặc định được chọn trên **val** theo tiêu chí khai báo trước (precision tối thiểu 0.8000 cho vùng giữa, 0.9500 cho vùng cao): low = 0.2600, high = 0.7700. Ngưỡng cho nhãn HATE giữ giá trị đặt tay vì chỉ 5 câu val khớp rule.

Trên test, pipeline đầy đủ:

| Mức | Precision | Recall | F1 |
|---|---|---|---|
| Mọi hành động khác ALLOW | 0.8651 | 0.8586 | 0.8618 |
| REVIEW hoặc REMOVE | 0.9395 | 0.6996 | 0.8020 |

**Nhận định nháp.**
- Tiêu chí precision đo gộp "từ ngưỡng trở lên", nên dải giữa yếu hơn nhiều: trong các bài bị `DEMOTE` trên test chỉ 0.6414 là độc hại thật. Hạ phân phối ở dải này sẽ ảnh hưởng nhiều bài lành; ngưỡng hiện hành đã được chọn lại trên gold_dev (mục 8).
- Bảng trên dùng ngưỡng hiện hành (chọn trên gold_dev), không phải ngưỡng chọn trên val.
- Ở prevalence giả định 5%, precision tại ngưỡng cao ước tính trên val chỉ còn 0.5176. Service hiện tắt tự gỡ.

## 4. Tầng rule và độ bền trước né tránh
Ba rule (người dùng duyệt) đạt precision 0.9000 nhưng recall chỉ 0.0113 trên test: đây là lưới an toàn, không phải bộ phân loại.

Recall của TF-IDF trên văn bản bị biến đổi (thô, rồi sau chuẩn hóa của tầng rule):

| Biến đổi | Thô | Sau chuẩn hóa |
|---|---|---|
| không biến đổi | 0.8586 | 0.8573 |
| chữ rộng đầy đủ | 0.6108 | 0.8573 |
| tách bằng dấu chấm | 0.7159 | 0.7559 |
| viết liền | 0.6070 | 0.6145 |

**Nhận định nháp.** Mô hình nhận văn bản thô nên nhiều kiểu né làm recall giảm rõ. Đưa chuẩn hóa của tầng rule vào trước mô hình lấy lại được phần lớn với một số kiểu, nhưng không cứu được viết liền. Service hiện chưa áp chuẩn hóa này cho mô hình: muốn áp cần hiệu chỉnh và đánh giá lại. Đây là hướng cải tiến trực tiếp nhất.

## 5. Kiểm tra gần-trùng
Có 25 câu test gần trùng với train. Accuracy toàn bộ là 0.8653, bỏ các câu đó là 0.8644. **Nhận định nháp:** ảnh hưởng nhỏ, không đổi kết luận.

## 6. Độ trễ (CPU, tải tuần tự)
TF-IDF, qua 5 lần đo trên máy phát triển: trung vị của p50 23.8 ms, p95 34.6 ms, p99 73.1 ms (p99 dao động đến 345.4 ms).

**Nhận định nháp.** Lần đo lặp đầu tiên cho thấy đuôi độ trễ cao do worker nền giữ khóa ghi mỗi lần thăm hàng đợi; đã sửa. Vẫn còn một số ít lần ghi DB rất chậm. Máy đo không được cô lập tải nền (tác giả cần ghi điều kiện thực tế). Chưa đo tải đồng thời.

PhoBERT (mô hình service đang dùng, một lần đo, 1633 request tuần tự trên CPU): p50 80.2 ms, p95 127.7 ms, p99 309.1 ms.

## 7. Newsfeed (MÔ PHỎNG)
| Hệ thống (MÔ PHỎNG, trung bình 5 seed) | NDCG@10 |
|---|---|
| ngẫu nhiên | 0.5147 |
| heuristic | 0.6075 |
| LambdaMART | 0.6181 |
| trần tham chiếu | 0.6622 |

LambdaMART trừ baseline tốt nhất: 0.0106 (dương ở 4 seed). Bỏ nhóm feature chủ đề làm giảm 0.0289.

**Nhận định nháp.** Trên dữ liệu mô phỏng, mô hình học hơn heuristic một khoảng nhỏ và không nhất quán ở mọi seed; phần lớn lợi ích đến từ việc đoán sở thích chủ đề, đúng với cách dữ liệu được sinh. Kết quả chỉ chứng minh pipeline và cách đánh giá hoạt động. Một lỗi để vị trí hiển thị lọt vào mô hình đã được phát hiện và sửa; cần nêu trong báo cáo.

## 8. Test vàng (bình luận nhóm sinh viên PTIT, hai người gán)
Cohen's kappa ba lớp 0.7177 trên 600 câu, 8 câu bất đồng được chốt. Mỗi nửa dev/test có 300 câu; số câu độc hại trong test là 7.

| gold_test | Precision | Recall | F1 |
|---|---|---|---|
| TF-IDF, lớp độc hại (ngưỡng 0,5) | 0.0588 | 0.2857 | 0.0976 |
| Pipeline, mọi hành động khác ALLOW | 0.0588 | 0.2857 | 0.0976 |
| Pipeline, REVIEW hoặc REMOVE | 0.4000 | 0.2857 | 0.3333 |

**Nhận định nháp.** Mức tối thiểu cho recall và FPR đặt trước khi xem test (`configs/quality.yaml`) **không đạt** ở phần recall. Recall trên test thấp hơn nhiều so với trên dev (0.7143), nơi ngưỡng được chọn. Với số câu độc hại ít như vậy, mỗi câu làm recall đổi rất mạnh, nên không kết luận được mức chính xác; chỉ kết luận được rằng mô hình huấn luyện trên ViHOS chưa được chứng minh là dùng được trên nguồn này. Gold không có câu HATE nên tầng rule và việc tự gỡ chưa được kiểm chứng. Không chỉnh ngưỡng theo kết quả test.

### So PhoBERT với TF-IDF trên gold_dev (tập dùng để chọn, không phải đánh giá cuối)
| gold_dev | PR-AUC | ECE | Recall (mọi hành động) | Precision (mọi hành động) |
|---|---|---|---|---|
| TF-IDF | 0.5474 | 0.0566 | 0.7143 | 0.1724 |
| PhoBERT | 0.6225 | 0.0326 | 0.8571 | 0.1818 |

**Nhận định nháp.** PhoBERT cao hơn trên dev, nhưng dev chỉ có 7 câu độc hại nên chênh lệch chỉ là vài câu, chưa đủ để kết luận.

### PhoBERT trên gold_test (chạy một lần, ngưỡng cố định trước đó)
| gold_test | Precision | Recall | F1 |
|---|---|---|---|
| PhoBERT, lớp độc hại (ngưỡng 0,5) | 0.1212 | 0.5714 | 0.2000 |
| Pipeline PhoBERT, mọi hành động khác ALLOW | 0.1212 | 0.5714 | 0.2000 |
| Pipeline PhoBERT, REVIEW hoặc REMOVE | 0.1333 | 0.2857 | 0.1818 |

**Nhận định nháp.** Với PhoBERT, mức tối thiểu đặt trước về recall và FPR **đạt**, nhưng sát mức: số câu độc hại ít đến mức lệch một câu là trượt. PR-AUC của PhoBERT trên test (0.2327) không hơn TF-IDF (0.2465), precision vẫn rất thấp, và phần lớn câu bắt được chỉ bị giảm hiển thị chứ chưa tới người duyệt. Đây là cải thiện có điều kiện, chưa phải bằng chứng mô hình dùng được.

## 9. Điều chưa làm được
Gold đủ lớn và có nhiều câu độc hại, có HATE; PhoBERT nhiều seed; gold_test mới cho các thay đổi sau này; tải đồng thời; dữ liệu newsfeed thật.
