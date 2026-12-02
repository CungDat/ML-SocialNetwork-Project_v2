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
python scripts/demo_e2e.py --up       # demo end-to-end bằng docker compose (cần Docker Desktop)
```
Service cần đã chạy `python tasks.py results` (mô hình TF-IDF); thiếu mô hình thì chạy chế độ chỉ dùng rule.
Endpoint moderator chỉ bật khi đặt biến môi trường `MODERATOR_TOKEN` (ít nhất 16 ký tự). Chỉ mở service trong mạng nội bộ.

Quy trình ra số liệu: commit mã, chạy `python tasks.py results`, rồi commit riêng thư mục `results/`.
Cần dữ liệu ViHOS trong `data/raw/vihos/` (xem `docs/data_cards/vihos.md`).
`make` vẫn dùng được trên Linux/Git Bash (Makefile giữ lại), nhưng không có sẵn trên Windows.

Trạng thái (2026-12-02): mã Sprint 1 và 2 đã có. Có: loader ViHOS, baseline TF-IDF, PhoBERT đã train trên Colab T4 (một seed), hiệu chỉnh xác suất, tầng rule (từ điển nháp), decision engine, bộ adversarial, bảng so sánh `results/comparison.md`.
Chưa có: test vàng, ngưỡng cuối chọn trên gold, từ điển được người duyệt (việc của người dùng); worker, circuit breaker, metrics và đo độ trễ của service (Sprint 3; đã có lõi quyết định, API HTTP, hàng đợi moderator và docker compose trong `services/moderation/`), vòng phản hồi và newsfeed (Sprint 4-5).
Model card: `docs/model_cards/`.
Nguồn dữ liệu: ViHOS train/test chính; VOZ-HSD chỉ phân tích. Chi tiết: `docs/specs/sprint1_data_baseline.md`, `docs/data_cards/`.
Review kỹ thuật: `docs/REVIEW_2026-11-15.md`.
