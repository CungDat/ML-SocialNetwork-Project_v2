# Spec Sprint 4 - Vòng phản hồi, retrain, giao diện duyệt, dữ liệu newsfeed mô phỏng

Trạng thái (2026-12-02): **đã duyệt** với các đề xuất ở mục 10 (câu 2-6). **Câu 1 (mục 2) đã chốt 2026-12-02: phương án A**; docs/QUY_TAC_DU_AN.md quy tắc 2 đã sửa.

## 1. Mục tiêu và mốc cắt
Xong khi: (a) đăng bài → ẩn hoặc vào hàng đợi → moderator duyệt → nhãn vào tập phản hồi → `retrain` một lệnh chạy được; (b) có dataset newsfeed mô phỏng và bảng feature không rò rỉ tương lai.

Theo kế hoạch tuần 4 là 7-13/12. **Cổng cắt:** hết 13/12 chưa có dữ liệu mô phỏng + feature → newsfeed chỉ còn baseline heuristic + LTR đơn giản.

Sprint 3 xong sớm. **Nợ vẫn còn và ảnh hưởng sprint này:** chưa có test vàng, ngưỡng và từ điển chưa duyệt. Nên dùng các ngày dư để gán gold (việc tay).

## 2. Mâu thuẫn cần quyết định: dữ liệu mô phỏng và quy tắc số 2
docs/QUY_TAC_DU_AN.md quy tắc 2 cấm dữ liệu tổng hợp trong kết quả báo cáo, và `write_report` chuyển mọi kết quả `synthetic=True` vào `results/smoke/`. Kế hoạch tuần 5 lại cần bảng LTR, baseline và ablation **trên dữ liệu mô phỏng**. Hai điều này không cùng đúng được.

| Phương án | Nội dung | Đánh đổi |
|---|---|---|
| A (đề xuất) | Sửa quy tắc 2: newsfeed được ghi vào thư mục kết quả mô phỏng riêng, mọi file và bảng gắn nhãn "MÔ PHỎNG"; moderation giữ nguyên quy tắc cũ | Phải sửa quy tắc đã chốt; số liệu chỉ chứng minh pipeline, không chứng minh hiệu quả thật |
| B | Giữ nguyên quy tắc; số newsfeed chỉ ở `results/smoke/`, báo cáo không đưa số | Chương newsfeed không có bảng kết quả |
| C | Dùng bộ dữ liệu công khai có thật (kế hoạch nêu MovieLens) | Giấy phép và nguồn tải bạn phải kiểm tra; miền khác mạng xã hội |

Sprint 4 chỉ sinh dữ liệu và feature, chưa ghi số đánh giá, nên làm được trước khi bạn chọn. Phải chọn trước tuần 5.

## 3. Phạm vi
| Mức | Nội dung |
|---|---|
| Lõi | xuất nhãn moderator, retrain một lệnh, registry + promote thủ công, bộ sinh mô phỏng, feature |
| Tiếp theo | giao diện duyệt Streamlit (kèm trang số đếm), đưa lại job `dead` |
| Tùy chọn | strike và kháng nghị bản tối thiểu |
| Không làm | shadow trực tuyến, tự động promote, retrain PhoBERT, LTR (tuần 5) |

## 4. Xuất nhãn moderator (4.1)
- `GET /export/labels` (cần token) trả các case đã có review; script ghi thành file trong `data/processed/` (git-ignore). Làm qua API để dùng được với DB nằm trong volume Docker.
- Đổi sang nhị phân: CLEAN → 0; OFFENSIVE, HATE → 1. Giữ nhãn gốc để phân tích rule.
- Loại: `moderator_id` thuộc danh sách thử nghiệm trong cấu hình (`demo`, `smoke`, ...); trùng khóa mà nhãn mâu thuẫn; **trùng `dedup_key` hoặc khóa rộng với val, test, gold**.
- Thống kê phải cộng khớp như `clean_dataframe`.
- **Thiên lệch chọn mẫu:** chỉ nội dung vào hàng đợi mới được gán nhãn, tức phần lớn do mô hình gắn cờ. Ghi vào data card và báo cáo.
- Nhãn moderator **không phải test vàng** và không dùng để đánh giá.

## 5. Retrain, registry, promote (4.2, 4.3)
```
python tasks.py retrain              # ViHOS train + phản hồi -> ứng viên
python tasks.py promote <id> --yes   # người chạy, sau khi xem so sánh
```
- Phản hồi **chỉ vào train**; val và test ViHOS không đổi; `assert_no_leakage` chạy trên kết quả ghép.
- Ứng viên được hiệu chỉnh lại trên val (nhiệt độ riêng), lưu thành gói: mô hình, nhiệt độ, manifest (sha256, hash dữ liệu, số nhãn phản hồi, commit).
- Registry là **thư mục + manifest**, một file con trỏ tới bản đang dùng. Kế hoạch ghi "bảng + checksum": đổi sang file vì retrain chạy trên máy còn DB nằm trong service.
- Service nạp bản mà con trỏ chỉ đến lúc khởi động; chưa có con trỏ thì dùng file như hiện nay. Rollback = promote bản cũ.
- **So sánh trước promote** (thay shadow trực tuyến): chạy ứng viên và bản đang dùng trên val và trên văn bản đã xuất; ghi chênh lệch chỉ số và số quyết định đổi.
- **Cổng:** macro-F1 trên gold-dev nếu có, nếu chưa thì trên ViHOS val, không được giảm quá biên trong cấu hình. Không dùng test để quyết định. Qua cổng vẫn cần người chạy lệnh promote.
- Không có phản hồi nào: lệnh vẫn chạy và ghi rõ số nhãn phản hồi bằng 0.
- Phản hồi do tự gõ để demo: chạy với cờ demo, kết quả vào `results/smoke/`.

## 6. Dữ liệu newsfeed mô phỏng (4.4)
- Sinh: người dùng, chủ đề, đồ thị bạn bè, bài đăng, impression, click, like, comment, có mốc thời gian; mọi tham số trong cấu hình, seed cố định.
- Lưu trong `data/_synthetic_do_not_report/` (thêm vào `.gitignore`). Không sinh văn bản giả cho kiểm duyệt; không trộn với dữ liệu moderation.
- **Chống vòng tròn (REVIEW F-27):** hành vi sinh từ biến ẩn (sở thích thật, chất lượng bài) mà bảng feature **không được chứa**; thêm nhiễu và thiên lệch vị trí. Data card ghi rõ công thức sinh.
- Giới hạn phải ghi trong báo cáo: LTR thắng baseline trên dữ liệu này chỉ cho thấy pipeline học được cấu trúc do chính ta đặt ra.

## 7. Feature (4.5)
- Mỗi dòng: (người xem, bài, thời điểm hiển thị) → affinity tác giả, độ khớp chủ đề theo lịch sử, độ mới, tương tác đã có, quan hệ bạn bè; nhãn là hành vi **sau** thời điểm đó.
- **Point-in-time:** feature chỉ dùng sự kiện xảy ra trước thời điểm hiển thị.
- Chia train/val/test **theo thời gian**.
- "embedding" trong kế hoạch: bản đầu dùng vector chủ đề từ lịch sử tương tác; không thêm mô hình embedding.

## 8. Giao diện duyệt (4.6) và nợ Sprint 3
- Streamlit (đã có trên máy), chạy cục bộ, chỉ gọi API bằng token; không đọc DB trực tiếp. Chưa đưa vào compose.
- Trang: hàng đợi, chi tiết case, quyết định, số đếm từ `/metrics`.
- **Văn bản người dùng chỉ hiển thị dạng văn bản thuần** (không markdown, không HTML), để link hay ảnh trong bài không được tải.
- `POST /jobs/requeue` (cần token): đưa job `dead` về hàng; đóng lỗ hổng "nội dung chưa từng được kiểm duyệt" của slice 3.4.

## 9. Test hàng rào và slice
Test viết trước code:
- Xuất nhãn: không lọt nhãn thử nghiệm, không lọt khóa của val/test/gold, thống kê cộng khớp, thiếu token bị từ chối.
- Retrain: phản hồi không xuất hiện ở val/test; cùng đầu vào cho cùng manifest; ứng viên không tự thành bản đang dùng.
- Promote: trượt cổng thì từ chối; gói sai checksum thì service không nạp; rollback được.
- Mô phỏng: cùng seed cùng dữ liệu; **đổi sự kiện tương lai không làm đổi feature quá khứ**; bảng feature không chứa biến ẩn; split theo thời gian không chồng lấn.
- UI: logic gọi API test được không cần trình duyệt; thử tay trên trình duyệt.

| Slice | Nội dung | Mức |
|---|---|---|
| 4.1 | xuất nhãn | lõi |
| 4.2 | retrain + gói ứng viên | lõi |
| 4.3 | so sánh, cổng, promote, service nạp theo con trỏ | lõi |
| 4.4 | bộ sinh mô phỏng + data card | lõi (cổng 13/12) |
| 4.5 | feature point-in-time + split thời gian | lõi (cổng 13/12) |
| 4.6 | UI Streamlit + requeue | tiếp theo |
| 4.7 | strike và kháng nghị tối thiểu: cần thêm `author_id` vào API (đổi schema), một bảng và một endpoint | tùy chọn |

**4.1 xong (2026-12-02):** `GET /export/labels`, `src/moderation/feedback.py`, `scripts/export_labels.py`, `configs/feedback.yaml`, `docs/data_cards/feedback.md`, test `tests/test_feedback.py`. Đã thử trên server thật với câu giả. Retrain (4.2) còn phải kiểm lại việc loại khóa val/test/gold trên dữ liệu ghép, vì gold có thể được thêm sau lần xuất.

**4.2 xong (2026-12-02):** `src/moderation/retrain.py`, `src/moderation/registry.py`, `scripts/retrain.py`, `python tasks.py retrain`, test `tests/test_retrain.py`. Chi tiết:
- Gói ở `models/registry/<id>/`; id suy từ dữ liệu train, val, cấu hình, seed và commit, nên chạy lại cùng đầu vào dùng lại gói cũ. Mã chưa commit thì luôn tạo gói mới.
- Chỉ chấm trên **val** (kết quả `retrain_<id>` trong `results/`, `--demo` vào `results/smoke/`); test ViHOS không được chấm.
- Câu phản hồi trái nhãn với đúng câu đó trong ViHOS train: mặc định **nhãn moderator thay nhãn ViHOS** (`on_train_conflict` trong `configs/feedback.yaml`; lựa chọn khác `drop_both`).
- Chưa có gì chuyển ứng viên thành bản đang dùng (4.3).

**4.3 xong (2026-12-02):** `src/moderation/promotion.py`, `scripts/promote.py`, `python tasks.py promote`, con trỏ `active.json` trong registry, service nạp theo con trỏ; test `tests/test_promotion.py`. Chi tiết:
- Không có `--yes` thì chỉ so sánh. Trượt cổng thì không promote (không có cờ ép).
- Rollback bỏ qua cổng nhưng vẫn kiểm checksum; quay được về mô hình mặc định.
- Ứng viên train bằng nhãn demo chỉ promote được với `--allow-demo`.
- Con trỏ hoặc gói đang dùng bị hỏng → service chạy rule-only, **không** tự quay về mô hình mặc định.
- Ứng viên train có phản hồi từ trước khi có gold_dev thì không được xét cổng trên gold; phải retrain.
- `/health` thêm `model_version`. Service phải khởi động lại mới nạp bản mới.
- Biên cổng trong `configs/feedback.yaml` là bản nháp.

**4.4 xong (2026-12-02):** `src/newsfeed/simulate.py`, `scripts/build_newsfeed_data.py`, `configs/newsfeed.yaml`, `docs/data_cards/newsfeed_sim.md`, test `tests/test_newsfeed_sim.py`. Biến ẩn lưu riêng ở thư mục `latent/`; `newsfeed_sim` nằm trong `synthetic_datasets` nên `write_report` từ chối coi nó là dữ liệu thật. Mọi hệ số mô phỏng trong cấu hình là giả định tự đặt, cần người xem lại.

**4.5 xong (2026-12-02):** `src/newsfeed/features.py`, `scripts/build_newsfeed_features.py`, test `tests/test_newsfeed_features.py` (cắt bỏ hoặc bịa thêm tương lai không đổi feature quá khứ; đối chiếu đếm lại bằng tay). **Mốc cắt 13/12 đã đạt:** có dữ liệu mô phỏng và feature. Chưa train mô hình xếp hạng nào (tuần 5).

**4.6 xong (2026-12-02):** `services/moderation_ui/{client.py, app.py}`, `python tasks.py ui`, `POST /jobs/requeue`, test `tests/test_moderation_ui.py` (gồm AppTest của Streamlit). Đã thử tay trên trình duyệt với câu giả: duyệt được case; văn bản chứa markdown, link và ảnh hiện nguyên dạng chữ, không phát sinh yêu cầu tải. Giới hạn: một token chung, tên moderator tự khai; ai mở được trang ở máy này đều duyệt được nếu token đặt trong biến môi trường; chưa đóng gói Docker.

**4.7 xong (2026-12-03), bản tối thiểu:** `author_id` tùy chọn ở `/moderate` và `/events`; strike chỉ sinh khi **moderator** chọn `REMOVE` (máy không tự tạo), hết hạn theo `strikes` trong `configs/policy.yaml`; `GET /authors/{id}/strikes`; `POST /cases/{id}/appeal` (đi qua backend như `/moderate`, mỗi case một lần), `GET /appeals`, `POST /appeals/{id}/resolve`. Kháng nghị được chấp nhận thì strike mất hiệu lực, `final_action` thành `ALLOW` và nhãn đó không vào tập phản hồi. Không ép người xử lý kháng nghị khác người duyệt đầu. Schema DB lên phiên bản 3 (DB cũ bị từ chối). Test `tests/test_strikes.py`.

File sẽ tạo:
```
src/moderation/{feedback.py, registry.py}   src/newsfeed/{simulate.py, features.py}
scripts/{export_labels.py, retrain.py, promote.py, build_newsfeed_data.py}
configs/{feedback.yaml, newsfeed.yaml}      services/moderation_ui/app.py
docs/data_cards/{feedback.md, newsfeed_sim.md}
```

## 10. Cần bạn quyết định hoặc làm
| # | Câu hỏi | Đề xuất |
|---|---|---|
| 1 | Dữ liệu mô phỏng trong báo cáo (mục 2) | A; quyết trước tuần 5 |
| 2 | Cổng promote khi chưa có gold | ViHOS val + người xác nhận |
| 3 | Registry bằng file thay vì bảng | Có |
| 4 | UI chạy cục bộ, chưa đóng gói Docker | Có |
| 5 | Strike và kháng nghị | để tùy chọn cuối sprint; nếu cắt, ghi là hướng phát triển |
| 6 | Cỡ dữ liệu mô phỏng | chọn theo thời gian chạy trên máy, đặt trong cấu hình |
| 7 | Gán nhãn gold, duyệt rule | việc tay, nên bắt đầu ngay |

## 11. Rủi ro
- Tuần 4 nhiều hạng mục (REVIEW F-26): thứ tự slice đặt để cắt 4.6-4.7 mà vẫn đạt tiêu chí xong.
- Nhãn phản hồi trong đồ án sẽ rất ít và do chính nhóm gõ: retrain chỉ chứng minh **cơ chế**, không kỳ vọng mô hình tốt hơn.
- Dữ liệu mô phỏng không đo được hiệu quả newsfeed thật.
