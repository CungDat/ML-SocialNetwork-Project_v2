# CLAUDE.md - ML-SocialNetwork-Project

Phần AI của đồ án "Nền tảng mạng xã hội tích hợp kiểm duyệt và gợi ý nội dung".
Hai module: (A) Moderation tiếng Việt kiểu integrity pipeline, (B) Newsfeed ranking.
Kế hoạch tổng: `docs/PLAN_6_TUAN.md` (bản sao của project Claude `claude/VIBECODING_PLAN_2026-11-15`), checklist: `claude/AI_CHECKLIST_MASTER`.

## Quy tắc bất di bất dịch
1. **Số liệu chỉ đến từ script** ghi vào `results/*.json` qua `src.moderation.evaluate.write_report`. Không tự gõ số vào báo cáo/README.
2. **Cấm dữ liệu tổng hợp trong kết quả báo cáo.** Dữ liệu tổng hợp chỉ ở `data/_synthetic_do_not_report/` hoặc `data/sample/` (smoke test). `write_report` tự chuyển kết quả `synthetic=True` sang `results/smoke/`. **Ngoại lệ duy nhất (người dùng chốt 2026-12-02, phương án A):** đánh giá newsfeed trên dữ liệu mô phỏng được vào báo cáo qua thư mục riêng `results/simulated/`, mọi file và bảng gắn nhãn "MÔ PHỎNG", không trộn vào bảng nào của dữ liệu thật. Moderation không có ngoại lệ. Chỉ vào thư mục đó khi `write_report` nhận `simulated_report=True`, dataset thuộc `simulation_datasets` và mã đã commit; mọi kết quả tổng hợp khác vẫn vào `results/smoke/`.
3. **Không rò rỉ**: mọi split phải qua `src.data.split.make_splits`, và `assert_no_leakage` phải xanh (có trong `python tasks.py test`).
4. **Seed cố định** (`configs/base.yaml: seed`), mọi hàm ngẫu nhiên nhận seed.
5. **Không hard-code đường dẫn/ngưỡng**: dùng `configs/*.yaml` qua `src.common.config.load_config`.
6. Không bịa dataset/đường dẫn tải. Nếu chưa chắc nguồn thật, hỏi người dùng và ghi vào `docs/data_cards/`.
7. Phần phải làm tay (không tự quyết): gán nhãn test vàng, giấy phép dataset, chọn ngưỡng cuối, nhận định trong báo cáo.

## Nguồn dữ liệu được phép (đã chốt 2026-11-15)
- **ViHOS** (MIT): nguồn train/test chính. Nhãn câu suy từ `index_spans` (có span = độc hại).
- **VOZ-HSD**: CHỈ PHÂN TÍCH. Nhãn do AI gán; dataset card cấm dùng để fine-tune. Không train, không dùng làm test.
- **UIT-ViHSD**: không dùng (giấy phép mâu thuẫn: HF ghi MIT, GitHub ghi chỉ nghiên cứu; người dùng đã quyết định bỏ). Mọi số liệu hiện chỉ đo trên ViHOS.
- **Test vàng**: tự gán, nguồn mạng xã hội thật, không lấy từ ViHOS/VOZ.
- `docs/PLAN_6_TUAN.md` là kế hoạch; nếu mâu thuẫn với mục này thì mục này thắng, rồi báo cho người dùng.

## Thiết kế moderation (đã chốt 2026-11-15)
- Mô hình ML **nhị phân** (P độc hại, đã hiệu chỉnh). Không cố huấn luyện OFFENSIVE vs HATE từ ViHOS.
- Nhãn HATE do **rule + gán tay**; vùng tin cậy tính trên P(độc hại), không trên nhãn argmax. Xem `docs/specs/sprint2_decision_engine.md` và mục `decision` trong `configs/policy.yaml`.
- Từ điển rule, whitelist, ngưỡng cuối do người dùng duyệt. **Trạng thái 2026-11-15:** theo yêu cầu "tự điền" của người dùng, AI đã soạn BẢN NHÁP `configs/rules.yaml` (3 rule HATE chọn bằng bằng chứng ViHOS train/val), `docs/community_standards.md` và công cụ test vàng; tất cả còn **chưa được con người duyệt** (có dòng cảnh báo trong file). **Cập nhật 2026-12-05:** người dùng giao AI tự chọn ngưỡng; `scripts/choose_thresholds.py` chọn default/OFFENSIVE trên ViHOS val theo tiêu chí khai báo trước, `thresholds.yaml` là `status: chosen_on_val` (không phải gold, service vẫn không tự gỡ). AI cũng tự vá chuẩn hóa của rule. `chosen_on_gold` chỉ sau khi có gold do người gán.
- **Test vàng không bao giờ do AI gán nhãn** (vô hiệu hóa phép đánh giá). Công cụ: `scripts/make_gold_template.py`, `scripts/kappa.py`, `scripts/split_gold.py`; dữ liệu ở `data/gold/` (git-ignore).

## Quy ước vận hành (Windows là môi trường chính)
- Dùng `python tasks.py <lệnh>` thay cho `make` (Windows không có `make`). Đặt `PYTHONUTF8=1` (tasks.py đã làm).
- Không `print` ký tự ngoài cp1252 nếu chưa gọi `src.common.console.setup_utf8()`; mọi `read_text`/`open` phải có `encoding="utf-8"`.
- Mọi số liệu, kể cả thống kê dữ liệu, ghi qua `write_report`; không sửa tay `results/*.json`.
- Không đọc `.env`/file bí mật. Hỏi trước khi tải file lớn. Chạy `git rev-parse --show-toplevel` trước khi commit và chỉ `git add` theo đường dẫn cụ thể (không `-A`).
- Khi sửa lỗi: viết test đỏ trước, rồi sửa, rồi chạy toàn bộ test. Commit nhỏ, nêu ID trong `docs/REVIEW_2026-11-15.md` nếu có.

## Cấu trúc
```
configs/   base.yaml, policy.yaml (nhãn + thang hành động), thresholds.yaml, data.yaml, rules.yaml (từ điển rule: người dùng duyệt, không tự điền), calibration.yaml, adversarial.yaml, gold.yaml, tfidf.yaml, phobert.yaml, compare.yaml (thresholds.yaml có `status`: placeholder / chosen_on_val / chosen_on_gold; chosen_on_gold chỉ sau khi chọn trên gold do người gán)
data/      raw/ processed/ (git-ignore), sample/ (smoke), _synthetic_do_not_report/
src/       common/ data/ moderation/ newsfeed/
services/  moderation/ moderation_ui/ recommendation/
tests/     pytest
docs/      specs/, community_standards.md, data_cards/, model_cards/
scripts/   sinh số liệu, công cụ gold, gói Colab
results/   *.json do script ghi; smoke/ cho kết quả không dùng báo cáo
```

## Lệnh
- `python tasks.py install` / `test` / `smoke` / `lint` / `clean` (Makefile tương đương chỉ dùng được ngoài Windows).
- Huấn luyện: `python -m src.moderation.train_tfidf`; `python -m src.moderation.train_phobert [--smoke]` (đầy đủ chạy trên Colab T4).
- `python tasks.py install --service` rồi `python tasks.py serve`: chạy moderation service cục bộ (token moderator đọc từ biến môi trường, không đọc `.env`).
- `python scripts/demo_e2e.py --up` (demo trong Docker); `python scripts/bench_latency.py [--url ... --label docker]` (đo độ trễ, không nằm trong `tasks.py results` vì số đo đổi theo lần chạy).
- `python scripts/export_labels.py` rồi `python tasks.py retrain`: vòng phản hồi; phản hồi chỉ vào train, ứng viên không tự thành bản đang dùng.
- `python tasks.py promote <id> [--yes]` / `promote --rollback --yes`: đổi mô hình đang dùng là **việc của người dùng**; không tự chạy với `--yes` trên registry thật.
- `python tasks.py report`: bảng và biểu đồ báo cáo từ `results/`. Quy trình gold: `docs/gold_workflow.md`.
- `python tasks.py results [--voz]`: tái tạo mọi `results/` chạy được trên máy; chỉ chạy khi mã đã commit, rồi commit `results/` riêng.
- `python scripts/make_colab_bundle.py`: gói mã cho `notebooks/colab_train_phobert.ipynb` khi chưa có remote.

## Quy trình mỗi slice
Đọc spec trong `docs/specs/` -> đề xuất kế hoạch và giả định -> chờ duyệt -> code + test -> `python tasks.py test` xanh -> commit nhỏ.

## Định nghĩa "xong"
Test xanh, file kết quả được ghi bởi code, spec được cập nhật nếu thiết kế đổi.
