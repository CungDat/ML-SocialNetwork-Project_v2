# ML-SocialNetwork-Project

Phần AI của đồ án mạng xã hội: Moderation tiếng Việt + Newsfeed ranking.
Xem `CLAUDE.md` (quy tắc), `docs/specs/` (spec từng sprint), kế hoạch 6 tuần trong project Claude `claude/VIBECODING_PLAN_2026-11-15`.

```
python tasks.py install   # cài thư viện (Windows/Colab/Linux; thay cho make)
python tasks.py test      # chạy toàn bộ test
python tasks.py smoke     # chạy thử pipeline trên mẫu nhỏ -> results/smoke/ (không dùng báo cáo)
```
`make` vẫn dùng được trên Linux/Git Bash (Makefile giữ lại), nhưng không có sẵn trên Windows.

Trạng thái (2026-11-15): Sprint 1 đang làm. Có: loader ViHOS, baseline TF-IDF, trainer PhoBERT (smoke), phân tích VOZ-HSD.
Chưa có: số liệu PhoBERT thật (chạy Colab T4), test vàng, decision engine.
Nguồn dữ liệu: ViHOS train/test chính; VOZ-HSD chỉ phân tích. Chi tiết: `docs/specs/sprint1_data_baseline.md`, `docs/data_cards/`.
Review kỹ thuật: `docs/REVIEW_2026-11-15.md`.
