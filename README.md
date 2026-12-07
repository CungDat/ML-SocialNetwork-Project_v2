# ML-SocialNetwork-Project

Phần AI của đồ án mạng xã hội: Moderation tiếng Việt + Newsfeed ranking.
Xem `CLAUDE.md` (quy tắc), `docs/specs/` (spec từng sprint), kế hoạch 6 tuần trong project Claude `claude/VIBECODING_PLAN_2026-11-15`.

```
python tasks.py install   # cài thư viện (Windows/Colab/Linux; thay cho make)
python tasks.py test      # chạy toàn bộ test
python tasks.py smoke     # chạy thử pipeline trên mẫu nhỏ -> results/smoke/ (không dùng báo cáo)
python tasks.py results   # tái tạo mọi results/ chạy được trên máy (mã phải commit trước; --voz thêm phân tích VOZ)
python scripts/make_colab_bundle.py   # gói mã cho notebooks/colab_train_phobert.ipynb (train PhoBERT trên Colab)
python tasks.py install --service     # thư viện cho moderation service
python tasks.py serve                 # chạy service ở http://127.0.0.1:8000 (tài liệu API: /docs)
python tasks.py install --ui          # thư viện giao diện duyệt
python tasks.py ui                    # giao diện duyệt ở http://127.0.0.1:8501 (service phải đang chạy)
python scripts/demo_e2e.py --up       # demo end-to-end bằng docker compose (cần Docker Desktop)
python scripts/bench_latency.py       # đo độ trễ /moderate -> results/ (mã phải commit trước)
python scripts/export_labels.py       # xuất nhãn moderator từ service đang chạy (cần MODERATOR_TOKEN)
python tasks.py retrain               # ViHOS train + nhãn đã xuất -> gói ứng viên (không tự thay mô hình đang dùng)
python tasks.py promote <id>          # so sánh với bản đang dùng; thêm --yes để promote, --rollback --yes để quay lại
python scripts/build_newsfeed_data.py # sinh dữ liệu newsfeed MÔ PHỎNG (không dùng làm số liệu thật)
python scripts/build_newsfeed_features.py   # feature point-in-time + chia theo thời gian trên dữ liệu đó
python tasks.py install --newsfeed    # LightGBM
python scripts/eval_newsfeed.py       # baseline + LambdaMART -> results/simulated/ (MÔ PHỎNG; cần cấu hình đã được duyệt)
python scripts/eval_newsfeed.py --robustness   # 5 seed, bootstrap, ablation (MÔ PHỎNG)
python scripts/eval_newsfeed_serving.py        # đánh giá kịch bản phục vụ trên ứng viên thật (MÔ PHỎNG)
python tasks.py serve-rec             # xếp hạng newsfeed ở http://127.0.0.1:8100 (dữ liệu MÔ PHỎNG)
python tasks.py ui-feed               # giao diện demo newsfeed ở http://127.0.0.1:8502 (dữ liệu MÔ PHỎNG)
python tasks.py pilot                 # chạy đồng thời moderation + live feed + gateway ở 127.0.0.1
python scripts/pilot_e2e.py           # kiểm tra đầu-cuối pilot với DB tạm (TF-IDF, không cần Docker)
python scripts/bench_rank.py          # đo độ trễ /rank -> results/simulated/
python tasks.py report                # bảng + biểu đồ cho báo cáo -> results/report/ (cần: install --report)
```
Service cần đã chạy `python tasks.py results` (mô hình TF-IDF); thiếu mô hình thì chạy chế độ chỉ dùng rule.
Endpoint moderator chỉ bật khi đặt biến môi trường `MODERATOR_TOKEN` (ít nhất 16 ký tự). Chỉ mở service trong mạng nội bộ.

Quy trình ra số liệu: commit mã, chạy `python tasks.py results`, rồi commit riêng thư mục `results/`.
Cần dữ liệu ViHOS trong `data/raw/vihos/` (xem `docs/data_cards/vihos.md`).
`make` vẫn dùng được trên Linux/Git Bash (Makefile giữ lại), nhưng không có sẵn trên Windows.

Trạng thái (2026-12-07): mã của kế hoạch đã có, gồm cả scorer PhoBERT tùy chọn (mặc định của service từ 2026-12-07; máy không có trọng số xem `docs/OPERATIONS.md`). Đã đánh giá trên test vàng do hai người gán: TF-IDF **không đạt** cổng chất lượng, PhoBERT **đạt sát mức** trên rất ít mẫu (xem `docs/READINESS.md`). Ngưỡng do người dùng chốt trên gold_dev (`status: chosen_on_gold`), tự gỡ đang tắt. Nháp chương thực nghiệm: `results/report/report_draft.md`.
**Chưa có:** test vàng do người gán (và mọi thứ phụ thuộc nó), từ điển rule và tiêu chuẩn được người duyệt, đọc và sửa nháp báo cáo, video demo, remote.
Sơ đồ: `docs/architecture.md`. Tích hợp web/app: `docs/INTEGRATION.md`. Demo: `docs/demo_runbook.md`. Gold: `docs/gold_workflow.md`. Báo cáo: `docs/report/outline.md`, `docs/report/newsfeed_template.md`.
Model card: `docs/model_cards/`.
Nguồn dữ liệu: ViHOS train/test chính; VOZ-HSD chỉ phân tích. Chi tiết: `docs/specs/sprint1_data_baseline.md`, `docs/data_cards/`.
Review kỹ thuật: `docs/REVIEW_2026-11-15.md`.
