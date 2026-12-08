# Spec Sprint 1 - Dữ liệu thật + baseline

Mục tiêu: có số liệu thật đầu tiên (TF-IDF+LR và PhoBERT) trên test ViHOS và test vàng.

## Quyết định nguồn dữ liệu (đã chốt)
- **Train và test chính: ViHOS** (MIT, [phusroyal/ViHOS](https://github.com/phusroyal/ViHOS)). Nhãn là span do người gán. Nhãn cấp câu suy ra: câu có span (`index_spans` không rỗng) = độc hại (1), còn lại = sạch (0). Giả định này ghi vào data card.
- **VOZ-HSD: chỉ phân tích, không train, không dùng làm nhãn huấn luyện.** Lý do: dataset card ghi nhãn AI chỉ dùng để phân tích dữ liệu, không để fine-tune. Giấy phép chỉ cho nghiên cứu.
- **UIT-ViHSD: không dùng.** HF ghi MIT, nhưng GitHub ghi chỉ nghiên cứu và không có file LICENSE. Phương án dùng làm tập đánh giá ngoài đã được cân nhắc và **người dùng quyết định bỏ** (2026-11-15). Hệ quả: chưa có bằng chứng domain shift cho đến khi có test vàng.

## Slice 1.1 - Nạp VOZ-HSD để phân tích (không train)
- Input: `data/raw/voz_hsd/data.csv` (đã xác nhận header `texts,labels,probs`, khoảng 10,7 triệu dòng).
- Việc: `scripts/analyze_voz.py` đọc theo chunk, phân tích phân bố nhãn, độ dài và `probs`. Không ghi tập train/val/test từ VOZ. Chưa làm: lấy mẫu để người kiểm tra chất lượng nhãn bán tự động.
- Ra: `docs/data_cards/voz_hsd.md` (nguồn, kích thước, phân bố nhãn, giấy phép, hạn chế: nhãn AI, chỉ phân tích) và `results/voz_analysis.json` do script ghi.
- Test: `tests/test_report_scripts.py`.

## Slice 1.2 - Nạp ViHOS + baseline TF-IDF + LR
- Input: `data/raw/vihos/data/Span_Extraction_based_version/{train,dev}.csv`, `data/raw/vihos/data/Test_data/test.csv`. Đã kiểm tra: train 8.844 dòng (48,5% độc hại), dev 1.106 (48,6%), test 1.106 (48,0%). Cột: `content`, `index_spans`.
- Việc: `src/data/load_vihos.py` suy nhãn câu từ `index_spans`, gộp ba file gốc, chạy `clean_dataframe` rồi chia lại bằng `make_splits` (quy tắc 3 của docs/QUY_TAC_DU_AN.md; bản split gốc của ViHOS có câu trùng giữa train và test).
- `src/moderation/train_tfidf.py`: char n-gram + word n-gram, LR; lưu mô hình + `results/tfidf_vihos_test.json` qua `write_report` (synthetic=False).
- Ra thêm: classification report, PR-AUC, ECE.
- Đánh giá trên VOZ như domain shift: **không làm**, vì dataset card chỉ cho dùng nhãn để phân tích dữ liệu.

## Slice 1.3 - Fine-tune PhoBERT (Colab T4)
**Đã chạy đầy đủ (2026-11-15), một seed (42):** `vinai/phobert-base`, 3 epoch, batch 32, lr 2e-5, max_len 128, fp16, Colab T4, 279 giây. Chọn epoch tốt nhất theo macro-F1 trên val (epoch 3). Kết quả: `results/phobert_vihos_test.json`, hiệu chỉnh `results/calibration_phobert_vihos.json`. Truy vết: mã nguồn commit `30e2f26` (cây làm việc sạch), `config_sha256` trên Colab trùng với trên máy; môi trường Colab torch 2.14.1+cu130, transformers 5.23.0, scikit-learn 1.6.1, pandas 2.2.3; pipeline dữ liệu trên Colab cho split giống hệt (7.619 / 1.633 / 1.633). Meta của hai file ghi `git_commit: unknown` vì Colab không có git; hai file được chép về máy qua checksum chuẩn hóa (JSON sắp khóa theo thứ tự chữ cái). Trọng số (epoch 3, mô hình tốt nhất), tokenizer và `logits.npz` được lưu trên Google Drive của tác giả tại `MyDrive/ML-SocialNetwork/phobert_vihos/` (7 file; `model.safetensors` 540 MB, sha256 bắt đầu bằng `894279f9d978711d`, đã đối chiếu nguồn và đích). Không có trong repo (thư mục `models/` bị git-ignore). Epoch 1-2 không được lưu lên Drive. Để dùng lại: tải thư mục về `models/phobert_vihos/`. Chưa có độ lệch giữa các seed, nên chênh lệch với TF-IDF (accuracy 0,886 so với 0,865 trên 1.633 mẫu) chưa kèm khoảng tin cậy.

- `src/moderation/train_phobert.py` (CLI, đọc `configs/phobert.yaml`). Train trên ViHOS. `notebooks/colab_train_phobert.ipynb` dùng gói mã `scripts/make_colab_bundle.py` (hoặc git clone khi có remote) rồi gọi script. Lưu checkpoint lên Drive là tùy chọn.
- Tách từ: **underthesea** (`configs/phobert.yaml: segmenter`), áp dụng cho train, eval; inference khi có service phải dùng cùng hàm `segment_texts`.
- Test: smoke train 50 bước trên sample để kiểm tra pipeline chạy (không dùng số liệu).

## Quyết định taxonomy (2026-11-15)
Mô hình baseline và PhoBERT là **nhị phân** (clean/toxic). OFFENSIVE vs HATE không học từ ViHOS: HATE do rule và gán tay quyết định. Chi tiết: `docs/specs/sprint2_decision_engine.md`.

## Slice 1.4 - Test vàng (LÀM TAY là chính)
**Công cụ đã có (2026-11-15), nhãn thì chưa:** `scripts/make_gold_template.py` (lấy mẫu từ CSV nguồn của bạn, loại trùng và trùng ViHOS, bỏ cột riêng tư, không ghi đè file đã gán), `scripts/kappa.py` (Cohen's kappa 3 lớp và nhị phân, thoát mã 2 nếu < `kappa_min`), `scripts/split_gold.py` (chốt nhãn, tách `gold_dev`/`gold_test` phân tầng, chặn khi kappa thấp hoặc bất đồng chưa giải quyết). Cấu hình: `configs/gold.yaml`; tiêu chuẩn: `docs/community_standards.md` (bản nháp AI, chờ bạn duyệt). **Việc con người vẫn cần làm:** chọn nguồn dữ liệu có quyền dùng, hai người gán độc lập, giải quyết bất đồng.
- Gold gán **3 nhãn** (CLEAN/OFFENSIVE/HATE) theo `docs/community_standards.md`. Mô hình nhị phân được đánh giá bằng cách gộp OFFENSIVE+HATE thành toxic; HATE dùng để đánh giá tầng rule.
- Số câu mẫu: `configs/gold.yaml: n_to_label` (600; chờ chốt so với 300 trong PLAN). Nguồn phải là mạng xã hội thật bạn có quyền dùng, KHÔNG lấy từ ViHOS hay VOZ.
- Ra: `data/gold/gold_dev.csv`, `data/gold/gold_test.csv` (git-ignore) + `docs/data_cards/gold.md`.

## Slice 1.5 - Bảng so sánh
- `scripts/compare.py` đọc các `results/*.json` (reportable=true) và dựng bảng Markdown: TF-IDF vs PhoBERT trên test ViHOS và test vàng; VOZ chỉ là dòng domain-shift riêng.

## Tiêu chí xong Sprint 1
- Kết quả thật TF-IDF và PhoBERT trên test ViHOS (**đã có**) và trên test vàng (**chưa có**); `python tasks.py test` xanh; data card ViHOS, VOZ, gold; kappa >= 0.6 (nếu thấp thì chỉnh lại guideline).

## Câu hỏi còn mở
1. Nguồn text mạng xã hội thật cho test vàng (Slice 1.4) và quyền sử dụng?
2. Chốt 300 hay 600 câu gold.

**Cập nhật 2026-12-07:** `results/phobert_vihos_test.json` và `calibration_phobert_vihos.json` hiện là lần train lại cùng cấu hình và seed **trên CPU của máy tác giả** (fp16 không có tác dụng trên CPU), commit `788ae60`, chọn epoch 2 theo macro-F1 val; trọng số ở `models/phobert_vihos/` (sha256 ghim trong `configs/service.yaml`). Đoạn mô tả lần chạy Colab bên trên là lịch sử; số của lần đó xem trong git trước commit `d5b2c1c`. Vẫn chỉ một seed mỗi lần.
