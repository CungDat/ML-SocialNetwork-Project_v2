# Model card: PhoBERT fine-tune (phân loại độc hại nhị phân)

## Mô hình
- Nền: `vinai/phobert-base`; đầu phân loại 2 lớp. Tham số: `configs/phobert.yaml`.
- Tiền xử lý bắt buộc: tách từ bằng underthesea (`segment_texts`), dùng giống nhau khi train và khi suy luận.
- Chọn epoch theo macro-F1 trên val; tập test chạm một lần ở cuối.

## Dữ liệu
- ViHOS, xem `docs/data_cards/vihos.md`.

## Lần chạy hiện có
- Một seed duy nhất, Colab T4, fp16. Chưa có độ lệch giữa các seed, nên không kết luận mức hơn kém so với baseline.
- Truy vết: hai file kết quả ghi `git_commit` là `unknown` (lần chạy đó trước khi gói mã mang `PROVENANCE.json`); mã dùng là commit `30e2f26`, `config_sha256` khi đó trùng với máy cục bộ. Lần chạy sau dùng `scripts/make_colab_bundle.py` sẽ ghi commit vào meta.
- Trọng số: Google Drive của tác giả, `MyDrive/ML-SocialNetwork/phobert_vihos/` (không có trong repo).

## Số liệu
Không chép số vào đây. Xem:
- `results/phobert_vihos_test.json`
- `results/calibration_phobert_vihos.json`
- `results/comparison.md`

## Hạn chế
- Chỉ đo trên ViHOS; chưa đo domain shift, chưa đo độ bền adversarial cho mô hình này.
- Chưa tích hợp vào pipeline (pipeline hiện dùng TF-IDF); chưa có mã suy luận phục vụ.
- Chưa đánh giá trên gold.
- Kế thừa thiên lệch của dữ liệu và của mô hình nền; từ chỉ nhóm danh tính có thể bị đánh giá cao hơn mức đáng.

**Cập nhật 2026-12-07:** `results/phobert_vihos_test.json` và `calibration_phobert_vihos.json` hiện là lần train lại cùng cấu hình và seed **trên CPU của máy tác giả** (fp16 không có tác dụng trên CPU), commit `788ae60`, chọn epoch 2 theo macro-F1 val; trọng số ở `models/phobert_vihos/` (sha256 ghim trong `configs/service.yaml`). Đoạn mô tả lần chạy Colab bên trên là lịch sử; số của lần đó xem trong git trước commit `d5b2c1c`. Vẫn chỉ một seed mỗi lần.
