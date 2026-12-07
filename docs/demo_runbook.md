# Kịch bản demo (để quay video dự phòng)

Câu thử là câu tự đặt, không phải số liệu. Việc quay video là việc tay.

## Chuẩn bị (làm trước)
```powershell
python tasks.py results
```
Bật Docker Desktop. Đặt token tạm cho phiên PowerShell (ít nhất 16 ký tự), dùng chung cho service và giao diện:
```powershell
$env:MODERATOR_TOKEN = [guid]::NewGuid().ToString('N')
```

## 1. Kiểm duyệt end-to-end (khoảng 3 phút)
```powershell
docker compose up -d --build --wait
```
```powershell
python scripts/demo_e2e.py
```
Chỉ ra: nội dung lành được `ALLOW`; nội dung độc hại vào hàng đợi; moderator quyết định; gửi lại nhận `final_action`.

## 2. Giao diện duyệt
```powershell
python tasks.py ui
```
Gửi thêm một bài qua `http://127.0.0.1:8000/docs`, duyệt trong giao diện, mở tab "Số đếm". Nói rõ: tự gỡ đang tắt, và mô hình chưa đạt cổng chất lượng trên test vàng.

## 3. Vòng phản hồi (nhãn demo)
```powershell
python scripts/export_labels.py --demo
```
```powershell
python tasks.py retrain --demo
```
Ứng viên demo không promote được nếu thiếu `--allow-demo`; mô hình đang dùng không tự đổi.

## 4. Mô hình lỗi
Đổi tên tạm thư mục `models` rồi khởi động lại service: `/health` báo `degraded`, quyết định chỉ dựa vào rule. Đổi tên lại, khởi động lại, worker chấm lại.

## 5. Newsfeed (MÔ PHỎNG)
```powershell
python scripts/build_newsfeed_data.py
```
```powershell
python scripts/build_newsfeed_features.py
```
```powershell
python scripts/eval_newsfeed.py
```
```powershell
python tasks.py serve-rec
```
Gọi `POST /rank` ở `http://127.0.0.1:8100/docs`; gắn `moderation_action: REMOVE` cho một bài để thấy nó biến mất. Luôn nói đây là dữ liệu mô phỏng.

## Dọn
```powershell
docker compose down
```
