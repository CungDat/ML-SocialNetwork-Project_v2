# Model card: LambdaMART xếp hạng newsfeed (MÔ PHỎNG)

**Chỉ được train và đánh giá trên dữ liệu tổng hợp.** Không dùng cho người dùng thật.

## Mô hình
- LightGBM lambdarank; nhóm là phiên; nhãn là click. Lưới tham số: mục `ranker` của `configs/newsfeed.yaml`, chọn theo NDCG trên val.
- Mã: `src/newsfeed/ranker.py`. Feature: `FEATURES` trong `src/newsfeed/features.py`. File mô hình nằm cạnh dữ liệu (git-ignore), tạo bởi `scripts/eval_newsfeed.py`.

## Dữ liệu
- Xem `docs/data_cards/newsfeed_sim.md`. Chia theo thời gian.

## Số liệu
Không chép số vào đây. Xem `results/simulated/newsfeed_robustness.md` (nhiều seed, dùng cho báo cáo) và `results/simulated/newsfeed_ranking.json` (một seed).

## Lỗi đã sửa
Thứ tự dòng theo vị trí hiển thị từng làm vị trí lọt vào mô hình qua cách LightGBM phá hòa; đã sửa và có test. Chi tiết ở `docs/specs/sprint5_newsfeed_ranking.md`.

## Hạn chế
- Cấu trúc dữ liệu do nhóm đặt ra, nên thắng baseline không chứng minh hiệu quả thật.
- Nhãn click chịu ảnh hưởng vị trí, chưa hiệu chỉnh.
- Service nạp lịch sử tại một mốc, không cập nhật khi đang chạy.
- Tín hiệu kiểm duyệt trong xếp hạng chưa đo được tác động.
