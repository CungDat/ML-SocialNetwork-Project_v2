# NHÁP chương thực nghiệm (AI soạn, tác giả phải đọc, sửa và chịu trách nhiệm)

> Số liệu được `python tasks.py report` điền từ `results/`; không sửa số trong file sinh ra. Nhận định là **bản nháp do AI viết** dựa trên số tại thời điểm soạn: nếu số đổi, đọc lại từng câu. Mục 1 đến 6 đo trên ViHOS; hiệu quả ngoài ViHOS xem mục test vàng (mục 8), và ở đó **cổng chất lượng không đạt**.

## 1. Dữ liệu và cách chia
ViHOS được gộp rồi chia lại: train {{vihos_splits|per_split.train.n|d}}, val {{vihos_splits|per_split.val.n|d}}, test {{vihos_splits|per_split.test.n|d}} câu. Nhãn câu suy từ span; đây là giả định của dự án. Tỉ lệ độc hại gần một nửa, không phải của một nền tảng thật.

## 2. Mô hình
| Mô hình | Accuracy | Macro-F1 | PR-AUC | ECE |
|---|---|---|---|---|
| TF-IDF + LR | {{tfidf_vihos_test|accuracy}} | {{tfidf_vihos_test|macro_f1}} | {{tfidf_vihos_test|pr_auc}} | {{tfidf_vihos_test|ece}} |
| PhoBERT (một seed) | {{phobert_vihos_test|accuracy}} | {{phobert_vihos_test|macro_f1}} | {{phobert_vihos_test|pr_auc}} | {{phobert_vihos_test|ece}} |

**Nhận định nháp.** PhoBERT cao hơn mô hình nền ở cả accuracy, Macro-F1 và PR-AUC trên cùng tập test. Mới có một lần train nên chưa nói được mức hơn này có bền qua các seed hay không. Service mặc định chấm bằng PhoBERT trên CPU (chậm hơn đáng kể); mô hình nền dùng trong Docker và vòng phản hồi.

**Hiệu chỉnh.** Temperature scaling fit trên val đưa ECE (theo lớp dương) của TF-IDF trên test từ {{calibration_tfidf_vihos|test_eval.before.ece_positive_class}} xuống {{calibration_tfidf_vihos|test_eval.after.ece_positive_class}}, không đổi thứ tự xếp hạng.

## 3. Ngưỡng
Chưa có test vàng, nên ngưỡng của nhãn độc hại mặc định được chọn trên **val** theo tiêu chí khai báo trước (precision tối thiểu {{threshold_selection_val|criteria.low_min_precision}} cho vùng giữa, {{threshold_selection_val|criteria.high_min_precision}} cho vùng cao): low = {{threshold_selection_val|chosen.low}}, high = {{threshold_selection_val|chosen.high}}. Ngưỡng cho nhãn HATE giữ giá trị đặt tay vì chỉ {{threshold_selection_val|n_val_rows_with_rule_hit|d}} câu val khớp rule.

Trên test, pipeline đầy đủ:

| Mức | Precision | Recall | F1 |
|---|---|---|---|
| Mọi hành động khác ALLOW | {{pipeline_vihos_test|any_action.precision}} | {{pipeline_vihos_test|any_action.recall}} | {{pipeline_vihos_test|any_action.f1}} |
| REVIEW hoặc REMOVE | {{pipeline_vihos_test|hard_action.precision}} | {{pipeline_vihos_test|hard_action.recall}} | {{pipeline_vihos_test|hard_action.f1}} |

**Nhận định nháp.**
- Tiêu chí precision đo gộp "từ ngưỡng trở lên", nên dải giữa yếu hơn nhiều: trong các bài bị `DEMOTE` trên test chỉ {{pipeline_vihos_test|actions.DEMOTE.toxic_rate}} là độc hại thật. Hạ phân phối ở dải này sẽ ảnh hưởng nhiều bài lành; ngưỡng hiện hành đã được chọn lại trên gold_dev (mục 8).
- Bảng trên dùng ngưỡng hiện hành (chọn trên gold_dev), không phải ngưỡng chọn trên val.
- Ở prevalence giả định 5%, precision tại ngưỡng cao ước tính trên val chỉ còn {{threshold_selection_val|at_chosen.1.precision_at_prevalence.0.05}}. Service hiện tắt tự gỡ.

## 4. Tầng rule và độ bền trước né tránh
Ba rule (người dùng duyệt) đạt precision {{rules_vihos_test|precision}} nhưng recall chỉ {{rules_vihos_test|recall}} trên test: đây là lưới an toàn, không phải bộ phân loại.

Recall của TF-IDF trên văn bản bị biến đổi (thô, rồi sau chuẩn hóa của tầng rule):

| Biến đổi | Thô | Sau chuẩn hóa |
|---|---|---|
| không biến đổi | {{adversarial_models_vihos|raw_input.unperturbed.recall}} | {{adversarial_models_vihos|rule_normalized_input_joined.unperturbed.recall}} |
| chữ rộng đầy đủ | {{adversarial_models_vihos|raw_input.per_kind.fullwidth.recall}} | {{adversarial_models_vihos|rule_normalized_input_joined.per_kind.fullwidth.recall}} |
| tách bằng dấu chấm | {{adversarial_models_vihos|raw_input.per_kind.dot_sep.recall}} | {{adversarial_models_vihos|rule_normalized_input_joined.per_kind.dot_sep.recall}} |
| viết liền | {{adversarial_models_vihos|raw_input.per_kind.concat.recall}} | {{adversarial_models_vihos|rule_normalized_input_joined.per_kind.concat.recall}} |

**Nhận định nháp.** Mô hình nhận văn bản thô nên nhiều kiểu né làm recall giảm rõ. Đưa chuẩn hóa của tầng rule vào trước mô hình lấy lại được phần lớn với một số kiểu, nhưng không cứu được viết liền. Service hiện chưa áp chuẩn hóa này cho mô hình: muốn áp cần hiệu chỉnh và đánh giá lại. Đây là hướng cải tiến trực tiếp nhất.

## 5. Kiểm tra gần-trùng
Có {{near_duplicates_vihos|n_near_duplicates|d}} câu test gần trùng với train. Accuracy toàn bộ là {{near_duplicates_vihos|all.accuracy}}, bỏ các câu đó là {{near_duplicates_vihos|without_near_duplicates.accuracy}}. **Nhận định nháp:** ảnh hưởng nhỏ, không đổi kết luận.

## 6. Độ trễ (CPU, tải tuần tự)
TF-IDF, qua {{latency_service_local_repeats|n_runs|d}} lần đo trên máy phát triển: trung vị của p50 {{latency_service_local_repeats|p50.median|ms}} ms, p95 {{latency_service_local_repeats|p95.median|ms}} ms, p99 {{latency_service_local_repeats|p99.median|ms}} ms (p99 dao động đến {{latency_service_local_repeats|p99.max|ms}} ms).

**Nhận định nháp.** Lần đo lặp đầu tiên cho thấy đuôi độ trễ cao do worker nền giữ khóa ghi mỗi lần thăm hàng đợi; đã sửa. Vẫn còn một số ít lần ghi DB rất chậm. Máy đo không được cô lập tải nền (tác giả cần ghi điều kiện thực tế). Chưa đo tải đồng thời.

PhoBERT (mô hình service đang dùng, một lần đo, {{latency_service_local_phobert|n|d}} request tuần tự trên CPU): p50 {{latency_service_local_phobert|latency_ms.p50|ms}} ms, p95 {{latency_service_local_phobert|latency_ms.p95|ms}} ms, p99 {{latency_service_local_phobert|latency_ms.p99|ms}} ms.

## 7. Newsfeed (MÔ PHỎNG)
| Hệ thống (MÔ PHỎNG, trung bình 5 seed) | NDCG@10 |
|---|---|
| ngẫu nhiên | {{simulated/newsfeed_robustness|summary.systems.random.ndcg@10.mean}} |
| heuristic | {{simulated/newsfeed_robustness|summary.systems.heuristic.ndcg@10.mean}} |
| LambdaMART | {{simulated/newsfeed_robustness|summary.systems.lambdamart.ndcg@10.mean}} |
| trần tham chiếu | {{simulated/newsfeed_robustness|summary.systems.oracle_reference.ndcg@10.mean}} |

LambdaMART trừ baseline tốt nhất: {{simulated/newsfeed_robustness|summary.lambdamart_minus_best.mean}} (dương ở {{simulated/newsfeed_robustness|summary.lambdamart_minus_best.seeds_positive|d}} seed). Bỏ nhóm feature chủ đề làm giảm {{simulated/newsfeed_robustness|summary.ablation.topic.mean}}.

**Nhận định nháp.** Trên dữ liệu mô phỏng, mô hình học hơn heuristic một khoảng nhỏ và không nhất quán ở mọi seed; phần lớn lợi ích đến từ việc đoán sở thích chủ đề, đúng với cách dữ liệu được sinh. Kết quả chỉ chứng minh pipeline và cách đánh giá hoạt động. Một lỗi để vị trí hiển thị lọt vào mô hình đã được phát hiện và sửa; cần nêu trong báo cáo.

## 8. Test vàng (bình luận nhóm sinh viên PTIT, hai người gán)
Cohen's kappa ba lớp {{gold_agreement|kappa_3class}} trên {{gold_agreement|n|d}} câu, {{gold_agreement|n_disagreements|d}} câu bất đồng được chốt. Mỗi nửa dev/test có {{gold_split|n_test|d}} câu; số câu độc hại trong test là {{tfidf_gold_test|per_class.toxic.support|d}}.

| gold_test | Precision | Recall | F1 |
|---|---|---|---|
| TF-IDF, lớp độc hại (ngưỡng 0,5) | {{tfidf_gold_test|per_class.toxic.precision}} | {{tfidf_gold_test|per_class.toxic.recall}} | {{tfidf_gold_test|per_class.toxic.f1}} |
| Pipeline, mọi hành động khác ALLOW | {{pipeline_gold_test|any_action.precision}} | {{pipeline_gold_test|any_action.recall}} | {{pipeline_gold_test|any_action.f1}} |
| Pipeline, REVIEW hoặc REMOVE | {{pipeline_gold_test|hard_action.precision}} | {{pipeline_gold_test|hard_action.recall}} | {{pipeline_gold_test|hard_action.f1}} |

**Nhận định nháp.** Mức tối thiểu cho recall và FPR đặt trước khi xem test (`configs/quality.yaml`) **không đạt** ở phần recall. Recall trên test thấp hơn nhiều so với trên dev ({{pipeline_gold_dev|any_action.recall}}), nơi ngưỡng được chọn. Với số câu độc hại ít như vậy, mỗi câu làm recall đổi rất mạnh, nên không kết luận được mức chính xác; chỉ kết luận được rằng mô hình huấn luyện trên ViHOS chưa được chứng minh là dùng được trên nguồn này. Gold không có câu HATE nên tầng rule và việc tự gỡ chưa được kiểm chứng. Không chỉnh ngưỡng theo kết quả test.

### So PhoBERT với TF-IDF trên gold_dev (tập dùng để chọn, không phải đánh giá cuối)
| gold_dev | PR-AUC | ECE | Recall (mọi hành động) | Precision (mọi hành động) |
|---|---|---|---|---|
| TF-IDF | {{tfidf_gold_dev|pr_auc}} | {{tfidf_gold_dev|ece}} | {{pipeline_gold_dev|any_action.recall}} | {{pipeline_gold_dev|any_action.precision}} |
| PhoBERT | {{phobert_gold_dev|pr_auc}} | {{phobert_gold_dev|ece}} | {{pipeline_phobert_gold_dev|any_action.recall}} | {{pipeline_phobert_gold_dev|any_action.precision}} |

**Nhận định nháp.** PhoBERT cao hơn trên dev, nhưng dev chỉ có {{phobert_gold_dev|per_class.toxic.support|d}} câu độc hại nên chênh lệch chỉ là vài câu, chưa đủ để kết luận.

### PhoBERT trên gold_test (chạy một lần, ngưỡng cố định trước đó)
| gold_test | Precision | Recall | F1 |
|---|---|---|---|
| PhoBERT, lớp độc hại (ngưỡng 0,5) | {{phobert_gold_test|per_class.toxic.precision}} | {{phobert_gold_test|per_class.toxic.recall}} | {{phobert_gold_test|per_class.toxic.f1}} |
| Pipeline PhoBERT, mọi hành động khác ALLOW | {{pipeline_phobert_gold_test|any_action.precision}} | {{pipeline_phobert_gold_test|any_action.recall}} | {{pipeline_phobert_gold_test|any_action.f1}} |
| Pipeline PhoBERT, REVIEW hoặc REMOVE | {{pipeline_phobert_gold_test|hard_action.precision}} | {{pipeline_phobert_gold_test|hard_action.recall}} | {{pipeline_phobert_gold_test|hard_action.f1}} |

**Nhận định nháp.** Với PhoBERT, mức tối thiểu đặt trước về recall và FPR **đạt**, nhưng sát mức: số câu độc hại ít đến mức lệch một câu là trượt. PR-AUC của PhoBERT trên test ({{phobert_gold_test|pr_auc}}) không hơn TF-IDF ({{tfidf_gold_test|pr_auc}}), precision vẫn rất thấp, và phần lớn câu bắt được chỉ bị giảm hiển thị chứ chưa tới người duyệt. Đây là cải thiện có điều kiện, chưa phải bằng chứng mô hình dùng được.

## 9. Điều chưa làm được
Gold đủ lớn và có nhiều câu độc hại, có HATE; PhoBERT nhiều seed; gold_test mới cho các thay đổi sau này; tải đồng thời; dữ liệu newsfeed thật.
