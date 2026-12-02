# Model card: TF-IDF + Logistic Regression (baseline)

## Mô hình
- Đặc trưng: n-gram ký tự và n-gram từ (TF-IDF); phân loại: Logistic Regression. Tham số: `configs/tfidf.yaml`.
- Đầu ra: P(độc hại), nhị phân. Hiệu chỉnh bằng temperature scaling (fit trên val).
- Mã: `src/moderation/train_tfidf.py`. File mô hình: `models/tfidf_vihos.joblib` (git-ignore; dựng lại bằng `python tasks.py results`).

## Dữ liệu
- Train/val/test: ViHOS, xem `docs/data_cards/vihos.md`. Không dùng VOZ-HSD.

## Số liệu
Không chép số vào đây. Xem:
- `results/tfidf_vihos_test.json` (test ViHOS)
- `results/calibration_tfidf_vihos.json` (trước/sau hiệu chỉnh)
- `results/adversarial_models_vihos.json` (độ bền trước biến đổi né tránh)
- `results/comparison.md` (bảng tổng hợp, precision theo prevalence)

## Mục đích sử dụng
Baseline để so sánh và là mô hình nhẹ cho pipeline hiện tại. Không dùng để gỡ nội dung tự động khi chưa chọn ngưỡng trên gold.

## Hạn chế
- Chỉ đo trên một nguồn (ViHOS); chưa có bằng chứng về domain shift.
- Prevalence của tập test cao hơn nhiều so với nền tảng thật, nên precision thực tế sẽ thấp hơn (xem bảng prevalence).
- Nhạy với né tránh: kéo dài ký tự, tách chữ, viết liền, chữ rộng đầy đủ làm giảm recall.
- Nhãn câu suy từ span của ViHOS; không phân biệt OFFENSIVE và HATE.
