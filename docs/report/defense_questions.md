# Câu hỏi hội đồng có thể hỏi

AI soạn câu hỏi và chỗ tìm bằng chứng. **Bạn tự viết và tập câu trả lời.**

| Câu hỏi | Xem ở đâu |
|---|---|
| Vì sao mô hình chỉ nhị phân mà lại có nhãn HATE? | `docs/specs/sprint2_decision_engine.md` |
| Nhãn câu của ViHOS lấy từ đâu, có sai lệch gì? | `docs/data_cards/vihos.md` |
| Vì sao không dùng VOZ-HSD và UIT-ViHSD? | `docs/QUY_TAC_DU_AN.md`, `docs/data_cards/voz_hsd.md` |
| Làm sao biết không rò rỉ giữa train và test? | `src/data/split.py` |
| Accuracy trên test cân bằng nói gì về nền tảng thật? | bảng prevalence trong `results/comparison.md` |
| PhoBERT hơn TF-IDF bao nhiêu và có chắc không (mấy seed)? | `docs/model_cards/phobert.md` |
| Vì sao service chạy TF-IDF mà không chạy PhoBERT? | `docs/specs/sprint3_moderation_service.md` |
| Mô hình hỏng thì nội dung nào lọt? | mục fallback trong spec Sprint 3 |
| Ngưỡng chọn thế nào? | `scripts/threshold_report.py`, `configs/thresholds.yaml` |
| Người dùng né bằng teencode thì sao, còn lỗ hổng nào? | `results/adversarial_models_vihos.json` |
| Retrain từ nhãn moderator có thiên lệch gì? | `docs/data_cards/feedback.md` |
| Dữ liệu newsfeed tự sinh thì LTR thắng có ý nghĩa gì? | `docs/data_cards/newsfeed_sim.md` |
| Ablation cho thấy gì, nhóm nào không đóng góp và vì sao? | `results/simulated/newsfeed_robustness.md` |
| Bạn từng phát hiện lỗi đánh giá nào? | `docs/specs/sprint5_newsfeed_ranking.md`, `docs/READINESS.md` |
| Phần nào do AI soạn, phần nào bạn tự làm và đã kiểm tra? | lịch sử commit, các dòng "chưa được con người duyệt" |
