# Bảng so sánh (tự sinh bởi scripts/compare.py, không sửa tay)

## 1. Hệ thống × tập đánh giá

| Hệ thống | Tập | n | Accuracy | Macro-F1 | F1 (độc hại) | PR-AUC | ECE thô | ECE hiệu chỉnh |
|---|---|---|---|---|---|---|---|---|
| Rule | ViHOS test | 1633 | 0.5156 | 0.3502 | 0.0222 | - | - | - |
| TF-IDF + LR | ViHOS test | 1633 | 0.8653 | 0.8652 | 0.8618 | 0.9401 | 0.0807 | 0.0220 |
| PhoBERT | ViHOS test | 1633 | 0.8861 | 0.8861 | 0.8842 | 0.9552 | 0.0495 | 0.0284 |
| Pipeline (mọi hành động khác ALLOW) ⚠ | ViHOS test | 1633 | 0.8653 | 0.8652 | 0.8618 | - | - | - |
| Pipeline (REVIEW hoặc REMOVE) ⚠ | ViHOS test | 1633 | 0.7783 | 0.7667 | 0.7145 | - | - | - |

⚠ **Ngưỡng chưa chọn trên gold** (`configs/thresholds.yaml: status: placeholder`): hàng pipeline chỉ cho thấy hành vi của ngưỡng mặc định, chưa phải kết quả cuối.

ECE thô là ECE theo độ tin cậy của lớp dự đoán (`evaluate.py`); ECE hiệu chỉnh là ECE theo P(độc hại) trên test sau temperature scaling fit trên val (`calibrate.py`). Hai định nghĩa khác nhau, so sánh trực tiếp hai cột này chỉ mang tính tham khảo.

## 2. Precision theo prevalence (REVIEW F-03)

| Hệ thống | Tập | Recall độc hại | Recall sạch | Precision @ 1% | Precision @ 5% | Precision @ 10% |
|---|---|---|---|---|---|---|
| Rule | ViHOS test | 0.0113 | 0.9988 | 0.0867 | 0.3309 | 0.5107 |
| TF-IDF + LR | ViHOS test | 0.8586 | 0.8717 | 0.0633 | 0.2605 | 0.4265 |
| PhoBERT | ViHOS test | 0.8886 | 0.8837 | 0.0716 | 0.2868 | 0.4591 |
| Pipeline (mọi hành động khác ALLOW) ⚠ | ViHOS test | 0.8586 | 0.8717 | 0.0633 | 0.2605 | 0.4265 |
| Pipeline (REVIEW hoặc REMOVE) ⚠ | ViHOS test | 0.5670 | 0.9808 | 0.2299 | 0.6087 | 0.7666 |

Precision@p = TPR·p / (TPR·p + (1−TNR)·(1−p)), với TPR/TNR là recall độc hại/sạch của chính hàng đó. Đây là **ước tính** giả định TPR/TNR không đổi khi prevalence đổi và tập test đại diện; không phải đo trực tiếp. Tập ViHOS có prevalence khoảng 49%, không phải của nền tảng thật.

## 3. Độ bền trước biến đổi né tránh (adversarial)

Recall độc hại gốc (chưa biến đổi): thô 0.8586, sau chuẩn hóa `joined` 0.8573; FPR gốc: thô 0.1283, sau chuẩn hóa 0.1319. n độc hại = 799, n sạch = 834, p_word = 0.6, seed = 42.

| Kiểu biến đổi | Phạm vi | Recall thô | Δ thô | Recall sau chuẩn hóa | Δ chuẩn hóa | FPR thô | FPR chuẩn hóa |
|---|---|---|---|---|---|---|---|
| elongate | trong phạm vi | 0.7297 | -0.1289 | 0.8573 | +0.0000 | 0.1307 | 0.1319 |
| dot_sep | trong phạm vi | 0.7159 | -0.1427 | 0.7559 | -0.1014 | 0.1439 | 0.1007 |
| space_sep | trong phạm vi | 0.7259 | -0.1327 | 0.7409 | -0.1164 | 0.2086 | 0.1103 |
| hyphen_sep | trong phạm vi | 0.6658 | -0.1927 | 0.7647 | -0.0926 | 0.1031 | 0.1127 |
| leet | trong phạm vi | 0.8023 | -0.0563 | 0.8511 | -0.0063 | 0.1223 | 0.1319 |
| zero_width | trong phạm vi | 0.7509 | -0.1076 | 0.8573 | +0.0000 | 0.1799 | 0.1319 |
| case_mix | trong phạm vi | 0.8586 | +0.0000 | 0.8586 | +0.0013 | 0.1283 | 0.1319 |
| accent_strip | lỗ hổng đã biết | 0.8611 | +0.0025 | 0.8623 | +0.0050 | 0.2434 | 0.2530 |
| inner_punct | lỗ hổng đã biết | 0.8060 | -0.0526 | 0.8310 | -0.0263 | 0.1882 | 0.2614 |
| homoglyph | lỗ hổng đã biết | 0.7997 | -0.0588 | 0.8060 | -0.0513 | 0.1331 | 0.1511 |
| fullwidth | lỗ hổng đã biết | 0.6108 | -0.2478 | 0.6133 | -0.2441 | 0.0863 | 0.0971 |
| concat | trong phạm vi | 0.6070 | -0.2516 | 0.6158 | -0.2416 | 0.0803 | 0.0863 |

Văn bản ViHOS test thật, biến đổi tự động có seed; Δ là thay đổi so với recall gốc. Chuẩn hóa `joined` là góc nhìn khử né tránh của tầng rule (`rules.py`) áp lên văn bản trước khi vào mô hình.

## 4. Chưa có số liệu

- **Rule** trên **Gold dev**: test vàng chưa gán (Slice 1.4)
- **Rule** trên **Gold test**: test vàng chưa gán (Slice 1.4)
- **TF-IDF + LR** trên **Gold dev**: test vàng chưa gán (Slice 1.4)
- **TF-IDF + LR** trên **Gold test**: test vàng chưa gán (Slice 1.4)
- **PhoBERT** trên **Gold dev**: test vàng chưa gán (Slice 1.4)
- **PhoBERT** trên **Gold test**: test vàng chưa gán (Slice 1.4)
- **Pipeline (mọi hành động khác ALLOW)** trên **Gold dev**: test vàng chưa gán (Slice 1.4)
- **Pipeline (mọi hành động khác ALLOW)** trên **Gold test**: test vàng chưa gán (Slice 1.4)
- **Pipeline (REVIEW hoặc REMOVE)** trên **Gold dev**: test vàng chưa gán (Slice 1.4)
- **Pipeline (REVIEW hoặc REMOVE)** trên **Gold test**: test vàng chưa gán (Slice 1.4)

## Phụ lục: mọi kết quả phân loại reportable

| Mô hình | Dữ liệu | Split | n | Accuracy | Macro-F1 | F1 (độc hại) | PR-AUC | ECE |
|---|---|---|---|---|---|---|---|---|
| vinai/phobert-base | vihos | test | 1633 | 0.8861 | 0.8861 | 0.8842 | 0.9552 | 0.0495 |
| tfidf_char_word_lr | vihos | test | 1633 | 0.8653 | 0.8652 | 0.8618 | 0.9401 | 0.0807 |
