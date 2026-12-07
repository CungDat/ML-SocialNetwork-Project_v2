# Bảng so sánh (tự sinh bởi scripts/compare.py, không sửa tay)

## 1. Hệ thống × tập đánh giá

| Hệ thống | Tập | n | Accuracy | Macro-F1 | F1 (độc hại) | PR-AUC | ECE thô | ECE hiệu chỉnh |
|---|---|---|---|---|---|---|---|---|
| Rule | ViHOS test | 1633 | 0.5156 | 0.3502 | 0.0222 | - | - | - |
| Rule | Gold dev | 300 | 0.9767 | 0.4941 | 0.0000 | - | - | - |
| Rule | Gold test | 300 | 0.9767 | 0.4941 | 0.0000 | - | - | - |
| TF-IDF + LR | ViHOS test | 1633 | 0.8653 | 0.8652 | 0.8618 | 0.9401 | 0.0807 | 0.0220 |
| TF-IDF + LR | Gold dev | 300 | 0.9133 | 0.6158 | 0.2778 | 0.5474 | 0.0566 | 0.0220 |
| TF-IDF + LR | Gold test | 300 | 0.8767 | 0.5157 | 0.0976 | 0.2465 | 0.0375 | 0.0220 |
| PhoBERT | ViHOS test | 1633 | 0.8788 | 0.8786 | 0.8745 | 0.9541 | 0.0287 | 0.0211 |
| PhoBERT | Gold dev | 300 | 0.9067 | 0.6250 | 0.3000 | 0.6225 | 0.0326 | 0.0211 |
| PhoBERT | Gold test | 300 | 0.8933 | 0.5714 | 0.2000 | 0.2327 | 0.0152 | 0.0211 |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | ViHOS test | 1633 | 0.8653 | 0.8652 | 0.8618 | - | - | - |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | Gold dev | 300 | 0.9133 | 0.6158 | 0.2778 | - | - | - |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | Gold test | 300 | 0.8767 | 0.5157 | 0.0976 | - | - | - |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | ViHOS test | 1633 | 0.8310 | 0.8273 | 0.8020 | - | - | - |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | Gold dev | 300 | 0.9733 | 0.7432 | 0.5000 | - | - | - |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | Gold test | 300 | 0.9733 | 0.6599 | 0.3333 | - | - | - |
| Pipeline PhoBERT (mọi hành động khác ALLOW) | Gold dev | 300 | 0.9067 | 0.6250 | 0.3000 | - | - | - |
| Pipeline PhoBERT (mọi hành động khác ALLOW) | Gold test | 300 | 0.8933 | 0.5714 | 0.2000 | - | - | - |
| Pipeline PhoBERT (REVIEW hoặc REMOVE) | Gold dev | 300 | 0.9567 | 0.7287 | 0.4800 | - | - | - |
| Pipeline PhoBERT (REVIEW hoặc REMOVE) | Gold test | 300 | 0.9400 | 0.5753 | 0.1818 | - | - | - |

ECE thô là ECE theo độ tin cậy của lớp dự đoán (`evaluate.py`); ECE hiệu chỉnh là ECE theo P(độc hại) trên test sau temperature scaling fit trên val (`calibrate.py`). Hai định nghĩa khác nhau, so sánh trực tiếp hai cột này chỉ mang tính tham khảo.

## 2. Precision theo prevalence (REVIEW F-03)

| Hệ thống | Tập | Recall độc hại | Recall sạch | Precision @ 1% | Precision @ 5% | Precision @ 10% |
|---|---|---|---|---|---|---|
| Rule | ViHOS test | 0.0113 | 0.9988 | 0.0867 | 0.3309 | 0.5107 |
| Rule | Gold dev | 0.0000 | 1.0000 | - | - | - |
| Rule | Gold test | 0.0000 | 1.0000 | - | - | - |
| TF-IDF + LR | ViHOS test | 0.8586 | 0.8717 | 0.0633 | 0.2605 | 0.4265 |
| TF-IDF + LR | Gold dev | 0.7143 | 0.9181 | 0.0810 | 0.3146 | 0.4921 |
| TF-IDF + LR | Gold test | 0.2857 | 0.8908 | 0.0257 | 0.1210 | 0.2252 |
| PhoBERT | ViHOS test | 0.8636 | 0.8933 | 0.0756 | 0.2987 | 0.4735 |
| PhoBERT | Gold dev | 0.8571 | 0.9078 | 0.0859 | 0.3287 | 0.5082 |
| PhoBERT | Gold test | 0.5714 | 0.9010 | 0.0551 | 0.2330 | 0.3908 |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | ViHOS test | 0.8586 | 0.8717 | 0.0633 | 0.2605 | 0.4265 |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | Gold dev | 0.7143 | 0.9181 | 0.0810 | 0.3146 | 0.4921 |
| Pipeline TF-IDF (mọi hành động khác ALLOW) | Gold test | 0.2857 | 0.8908 | 0.0257 | 0.1210 | 0.2252 |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | ViHOS test | 0.6996 | 0.9568 | 0.1407 | 0.4603 | 0.6430 |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | Gold dev | 0.5714 | 0.9829 | 0.2527 | 0.6380 | 0.7882 |
| Pipeline TF-IDF (REVIEW hoặc REMOVE) | Gold test | 0.2857 | 0.9898 | 0.2199 | 0.5949 | 0.7561 |
| Pipeline PhoBERT (mọi hành động khác ALLOW) | Gold dev | 0.8571 | 0.9078 | 0.0859 | 0.3287 | 0.5082 |
| Pipeline PhoBERT (mọi hành động khác ALLOW) | Gold test | 0.5714 | 0.9010 | 0.0551 | 0.2330 | 0.3908 |
| Pipeline PhoBERT (REVIEW hoặc REMOVE) | Gold dev | 0.8571 | 0.9590 | 0.1745 | 0.5242 | 0.6993 |
| Pipeline PhoBERT (REVIEW hoặc REMOVE) | Gold test | 0.2857 | 0.9556 | 0.0611 | 0.2531 | 0.4171 |

Precision@p = TPR·p / (TPR·p + (1−TNR)·(1−p)), với TPR/TNR là recall độc hại/sạch của chính hàng đó. Đây là **ước tính** giả định TPR/TNR không đổi khi prevalence đổi và tập test đại diện; không phải đo trực tiếp. Tập ViHOS có prevalence khoảng 49%, không phải của nền tảng thật.

## 3. Độ bền trước biến đổi né tránh (adversarial)

Recall độc hại gốc (chưa biến đổi): thô 0.8586, sau chuẩn hóa `joined` 0.8573; FPR gốc: thô 0.1283, sau chuẩn hóa 0.1319. n độc hại = 799, n sạch = 834, p_word = 0.6, seed = 42.

| Kiểu biến đổi | Phạm vi | Recall thô | Δ thô | Recall sau chuẩn hóa | Δ chuẩn hóa | FPR thô | FPR chuẩn hóa |
|---|---|---|---|---|---|---|---|
| elongate | trong phạm vi | 0.7297 | -0.1289 | 0.8573 | +0.0000 | 0.1307 | 0.1319 |
| dot_sep | trong phạm vi | 0.7159 | -0.1427 | 0.7559 | -0.1014 | 0.1439 | 0.1007 |
| space_sep | trong phạm vi | 0.7259 | -0.1327 | 0.7409 | -0.1164 | 0.2086 | 0.1103 |
| hyphen_sep | trong phạm vi | 0.6658 | -0.1927 | 0.7635 | -0.0939 | 0.1031 | 0.1127 |
| leet | trong phạm vi | 0.8023 | -0.0563 | 0.8511 | -0.0063 | 0.1223 | 0.1319 |
| zero_width | trong phạm vi | 0.7509 | -0.1076 | 0.8573 | +0.0000 | 0.1799 | 0.1319 |
| case_mix | trong phạm vi | 0.8586 | +0.0000 | 0.8586 | +0.0013 | 0.1283 | 0.1319 |
| accent_strip | lỗ hổng đã biết | 0.8611 | +0.0025 | 0.8623 | +0.0050 | 0.2434 | 0.2530 |
| inner_punct | trong phạm vi | 0.8060 | -0.0526 | 0.8611 | +0.0038 | 0.1882 | 0.1319 |
| homoglyph | trong phạm vi | 0.7997 | -0.0588 | 0.8573 | +0.0000 | 0.1331 | 0.1319 |
| fullwidth | trong phạm vi | 0.6108 | -0.2478 | 0.8573 | +0.0000 | 0.0863 | 0.1319 |
| concat | trong phạm vi | 0.6070 | -0.2516 | 0.6145 | -0.2428 | 0.0803 | 0.0863 |

Văn bản ViHOS test thật, biến đổi tự động có seed; Δ là thay đổi so với recall gốc. Chuẩn hóa `joined` là góc nhìn khử né tránh của tầng rule (`rules.py`) áp lên văn bản trước khi vào mô hình.

## 4. Chưa có số liệu

- **Pipeline PhoBERT (mọi hành động khác ALLOW)** trên **ViHOS test**: chưa đo pipeline PhoBERT trên ViHOS
- **Pipeline PhoBERT (REVIEW hoặc REMOVE)** trên **ViHOS test**: chưa đo pipeline PhoBERT trên ViHOS

## Phụ lục: mọi kết quả phân loại reportable

| Mô hình | Dữ liệu | Split | n | Accuracy | Macro-F1 | F1 (độc hại) | PR-AUC | ECE |
|---|---|---|---|---|---|---|---|---|
| phobert_vihos | gold | dev | 300 | 0.9067 | 0.6250 | 0.3000 | 0.6225 | 0.0326 |
| phobert_vihos | gold | test | 300 | 0.8933 | 0.5714 | 0.2000 | 0.2327 | 0.0152 |
| vinai/phobert-base | vihos | test | 1633 | 0.8788 | 0.8786 | 0.8745 | 0.9541 | 0.0287 |
| tfidf_char_word_lr | gold | dev | 300 | 0.9133 | 0.6158 | 0.2778 | 0.5474 | 0.0566 |
| tfidf_char_word_lr | gold | test | 300 | 0.8767 | 0.5157 | 0.0976 | 0.2465 | 0.0375 |
| tfidf_char_word_lr | vihos | test | 1633 | 0.8653 | 0.8652 | 0.8618 | 0.9401 | 0.0807 |
