# Từ test vàng đến ngưỡng cuối (việc tay của bạn, mỗi bước một lệnh)

1. Duyệt `docs/community_standards.md` và `configs/rules.yaml` (đang là bản nháp do AI soạn).
2. Tạo file gán từ nguồn mạng xã hội thật bạn có quyền dùng:
```powershell
python scripts/make_gold_template.py --source đường_dẫn_file.csv
```
3. Hai người gán độc lập bằng giao diện (mỗi người chỉ thấy bảng của mình), rồi ghép và chốt câu bất đồng:
```powershell
python tasks.py label --annotator a
```
```powershell
python tasks.py label --annotator b
```
```powershell
python tasks.py merge-gold
```
```powershell
python tasks.py label --annotator final
```
Tính kappa (đo trên nhãn trước khi chốt) và chia:
```powershell
python scripts/kappa.py
```
```powershell
python scripts/split_gold.py
```
4. Đánh giá và xem đường ngưỡng trên **gold_dev**:
```powershell
python scripts/eval_gold.py --split dev
```
```powershell
python scripts/threshold_report.py
```
5. **Bạn** chọn ngưỡng, ghi vào `configs/thresholds.yaml`, đổi `status: chosen_on_gold`, commit.
6. Đánh giá cuối trên gold_test, một lần:
```powershell
python scripts/eval_gold.py --split test --final
```
```powershell
python scripts/compare.py
```
7. Đặt mức cổng chất lượng trong `configs/quality.yaml`, commit cả `results/`.

AI không gán nhãn vàng. Vòng đầu đã làm xong ngày 2026-12-07 (kết quả trong `results/`); gold_test đã được xem một lần, vòng sau cần dữ liệu test mới.
