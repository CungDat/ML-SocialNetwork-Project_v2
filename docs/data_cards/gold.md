# Data card: test vàng (gold)

**Trạng thái (2026-12-07): đã gán và đánh giá.** Hai người gán độc lập (do người dùng tổ chức; tên người gán: người dùng điền), người dùng chốt các câu bất đồng, chia dev/test bằng `scripts/split_gold.py`. Số liệu: `results/gold_agreement.json`, `results/gold_split.json`. Rất ít câu độc hại và không có câu HATE trong nhãn cuối.

## Mục đích
Đo mô hình trên nguồn khác ViHOS (domain shift), chọn ngưỡng (gold_dev) và đánh giá cuối (gold_test).

## Nguồn
- Hugging Face `p-storm/ptit-facebook-comments-spamham`, commit `5b904713bb2896ab8f6ff336545b9debd2489724`, file `labeled_v7.csv`, sha256 `7305d712996da3ff0dce1ea4142844b7629e9880bcac47ee38934f0b6e6cfbee`. Tải ngày 2026-12-05.
- Theo trang dữ liệu: bình luận thu từ các nhóm Facebook công khai liên quan đến sinh viên PTIT.
- Giấy phép ghi trên trang: **CC BY-NC 4.0** (phi thương mại, ghi nguồn). Người dùng chấp nhận ngày 2026-12-05 để dùng cho đồ án. Trích dẫn theo mục citation trên trang dữ liệu.
- Trang mô tả nêu tên file và số dòng không khớp với kho; con số dùng ở đây là số đếm từ file đã tải (`results/gold_source_ptit_facebook.json`).

## Xử lý
- Chỉ giữ cột `text`. **Bỏ toàn bộ nhãn spam/ham** (có AI gợi ý) và các cột khác.
- `scripts/prepare_gold_source.py` che số điện thoại, email, link và tên đứng đầu câu. Che theo mẫu: **còn có thể sót** tên giữa câu, biệt danh.
- `scripts/make_gold_template.py` lấy mẫu ngẫu nhiên theo seed, loại câu trùng nhau và trùng ViHOS.
- File dữ liệu nằm trong `data/gold/` (git-ignore). Không commit, không công bố lại nguyên văn.

## Gán nhãn
Hai người gán độc lập bằng `python tasks.py label --annotator a` và `--annotator b`, rồi `python tasks.py merge-gold`, `python scripts/kappa.py`, `python tasks.py label --annotator final`, `python scripts/split_gold.py`. Các bước sau đó: `docs/gold_workflow.md`.

## Cần người điền
- Ai gán, ngày gán.
- Kappa và phân bố nhãn: lấy từ file do script ghi, không gõ tay.

## Hạn chế
- Một nguồn duy nhất: nhóm sinh viên một trường; không đại diện cho mạng xã hội Việt Nam.
- Bộ gốc làm cho lọc spam; **tỉ lệ vi phạm có thể rất thấp**, khi đó recall đo được kém tin cậy.
- Nếu nhãn HATE chỉ có đúng một câu thì `split_gold.py` từ chối chia (cần 0 hoặc ít nhất 2).
- Câu trả lời được tách khỏi bài gốc nên người gán thiếu ngữ cảnh.

## Ràng buộc
- Không lấy từ ViHOS hay VOZ-HSD. Không dùng AI gán hoặc gợi ý nhãn vàng.

## Bộ nhãn thay thế do AI gán (2026-12-06, theo yêu cầu của người dùng)
- `data/gold/ai_proxy/proxy_labeled.csv` (git-ignore): cùng 600 câu của `to_label.csv`, nhãn do AI gán, **một người gán, không kappa, chưa có ai kiểm**. Bộ này không được dùng cho gold: nhãn gold nằm riêng trong `to_label.csv`.
- **Đây không phải test vàng** và không thay thế nó: AI vừa là người gán vừa là hệ thống được đo, nên chỉ dùng để phát hiện sớm vấn đề (ví dụ domain shift), không để chọn ngưỡng cuối hay đặt `chosen_on_gold`.
- Chạy: `python scripts/eval_ai_proxy.py` -> `results/ai_proxy_ptit_eval.json` (gắn nhãn `AI_PROXY`). Số liệu lấy từ file đó, không gõ tay ở đây.
- Tỉ lệ nội dung vi phạm trong mẫu rất thấp, nên số mẫu dương quá ít để chọn ngưỡng; file kết quả có trường `reliability`.

## Đợt gán để huấn luyện (2026-12-07)
`python scripts/make_train_batch.py` -> `data/gold/train_batch/to_label.csv` (git-ignore): câu từ cùng nguồn PTIT, không trùng gold và ViHOS, phần lớn là câu mô hình hiện tại chấm cao nhất, phần còn lại ngẫu nhiên. Người gán (không AI), không xem điểm. **Chỉ dùng để huấn luyện**, không để đánh giá vì được chọn theo mô hình.

Đưa nhãn đợt này vào train: `python scripts/export_train_batch.py` rồi `python tasks.py retrain` (ra ứng viên, không tự thay bản đang dùng; không đánh giá lại bằng gold_test đã dùng).
