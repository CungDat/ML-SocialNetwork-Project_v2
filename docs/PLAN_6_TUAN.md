# PLAN VIBECODING PHẦN AI - 6 TUẦN, XUẤT PHÁT TỪ CON SỐ 0 (bản 15/11/2026)

(Bản sao của `claude/VIBECODING_PLAN_2026-11-15` trong Project "Đồ án tốt nghiệp" trên claude.ai.)

Giả định (đã xác nhận): chỉ làm phần AI; còn ~6 tuần (16/11 -> ~27/12); chưa có dữ liệu thật, chưa có model, chưa có kết quả nào. Mọi con số cũ (PHASE_1_EXECUTION_COMPLETE, PROGRESS.md) là dữ liệu tổng hợp, **bỏ hết**.

## 1. Phạm vi chốt
**Làm (P0)**
- Moderation end-to-end: policy -> rule -> PhoBERT -> calibration -> decision engine -> API -> hàng đợi moderator -> vòng phản hồi/retrain 1 lệnh.
- Đánh giá nghiêm túc: test vàng tự gán nhãn, baseline TF-IDF, adversarial, độ trễ.
- Newsfeed LTR (LightGBM) trên dữ liệu mô phỏng có ghi rõ, so với baseline không học, có ablation.

**Cắt (ghi vào báo cáo là hướng phát triển)**
- Ảnh/video (A12), Two-Tower, Terraform/HPA, giải thích token, distill.
- Kafka đầy đủ: dùng queue đơn giản (Redis Streams hoặc bảng Postgres), **giữ idempotency + retry + trace**.
- Kháng nghị/strike: bản tối thiểu (bảng + 1 endpoint).

**Cổng cắt phạm vi:** hết tuần 3 chưa có moderation end-to-end -> bỏ newsfeed sâu, dồn vào moderation. Hết tuần 4 chưa có data mô phỏng + feature -> newsfeed chỉ baseline heuristic + LTR đơn giản.

## 2. Nguyên tắc vibecoding
1. Spec ngắn trước, code sau; mỗi slice 2-4 giờ, có test, commit nhỏ.
2. Số liệu chỉ từ script ghi vào `results/*.json` (`write_report` tự tách kết quả tổng hợp vào `results/smoke/`).
3. Test hàng rào: rò rỉ train/test, bảng ngưỡng decision engine, idempotency, hợp đồng event.
4. Không giao cho AI: gán nhãn test vàng, giấy phép dataset, chọn ngưỡng cuối, nhận định trong báo cáo.
5. Quy trình slice: AI đề xuất kế hoạch + giả định -> bạn duyệt -> code -> `python tasks.py test` -> review diff -> commit.
6. Báo cáo viết song song từ tuần 3.

Mẫu prompt:
```
Đọc CLAUDE.md và docs/specs/<slice>.md.
Mục tiêu: <1 câu>. Ràng buộc: config qua configs/*.yaml, có unit test, không đụng file ngoài <thư mục>.
Xong khi: <lệnh test> xanh và <file results> được ghi ra bởi code.
Trước khi code: liệt kê kế hoạch và giả định, chờ tôi duyệt.
```

## 3. Lộ trình

> **Trạng thái 2026-12-02** (đang trong tuần 3): mã của tuần 1-2 đã có (dữ liệu ViHOS, TF-IDF, PhoBERT một seed, rule nháp, hiệu chỉnh, decision engine, adversarial, bảng so sánh). **Còn nợ tuần 1-2:** test vàng và ngưỡng cuối (việc tay). **Tuần 3 (service): xong phần lõi, slice 3.1-3.3, moderation end-to-end chạy bằng docker compose, có worker, circuit breaker, `/metrics` và số đo độ trễ (3.4-3.5); còn điều kiện đo và nhận định (việc tay), xem `docs/specs/sprint3_moderation_service.md`; cổng cắt phạm vi là cuối tuần 3 (6/12):** nếu chưa có moderation end-to-end thì bỏ newsfeed sâu theo mục 1.

### Tuần 1 (16-22/11): Nền móng + dữ liệu thật + baseline
- Ngày 1 - XONG: khung repo (CLAUDE.md, Makefile, configs, preprocess, split chống rò rỉ, evaluate, policy).
- Ngày 1-2 (tay): duyệt `configs/policy.yaml`, viết `docs/community_standards.md`. **Nguồn dữ liệu đã chốt (2026-11-15):** ViHOS (MIT) là nguồn train/test chính; VOZ-HSD **chỉ để phân tích** (nhãn AI, card cấm dùng để fine-tune); UIT-ViHSD chưa dùng (giấy phép mâu thuẫn). Xem `docs/specs/sprint1_data_baseline.md`.
- Ngày 2-4 (vibecode): loader ViHOS (nhãn câu suy từ span), clean + split, data card; baseline TF-IDF + LR; `train_phobert.py` + notebook Colab T4 (tách từ tiếng Việt). VOZ-HSD: chỉ script phân tích.
- Ngày 3-7 (tay, song song): gán nhãn test vàng (**chờ chốt 300 hay 600 câu**: spec lấy mẫu 600, xem `docs/REVIEW_2026-11-15.md` F-04; 2 người nếu có, tính kappa); AI viết tool gán nhãn.
- Xong khi: `results/` có TF-IDF và PhoBERT trên test ViHOS; test vàng v1.

### Tuần 2 (23-29/11): Rule + calibration + decision engine
**Chốt thiết kế:** mô hình nhị phân (P độc hại); HATE do rule + gán tay. Spec: `docs/specs/sprint2_decision_engine.md`.
- Vibecode: chuẩn hóa cho rule (kéo dài ký tự, bỏ dấu giả, leetspeak), rule + whitelist trong YAML/DB, đo precision/recall tầng rule; temperature scaling + ECE + reliability diagram; decision engine (ngưỡng theo nhãn, trace đầy đủ); tập adversarial bán tự động.
- Tay: duyệt từ điển/whitelist; chọn ngưỡng từ PR curve trên test vàng; đọc phân tích lỗi.
- Xong khi: bảng so sánh rule / TF-IDF / PhoBERT / pipeline trên test ViHOS + gold + adversarial.
- **Cổng cắt phạm vi bổ sung (cuối tuần 2):** pipeline offline (rule + model + calibration + decision engine) phải có bảng so sánh trên gold; nếu trượt, cắt hàng đợi/Postgres tuần 3 thành bảng đơn giản.
- Báo cáo đánh giá phải kèm precision/recall tại nhiều prevalence (1%, 5%, 10%), không chỉ accuracy ở prevalence của tập test (F-03).

### Tuần 3 (30/11-6/12): Moderation Service end-to-end - MỐC CẮT PHẠM VI
- Vibecode: FastAPI `/moderate`, `/health`, `/metrics`; Postgres schema (`moderation_cases`, `decisions`, `rules`, `model_versions`); API hàng đợi moderator (ưu tiên theo mức nghiêm trọng x tin cậy x tuổi case); consumer queue idempotency + retry + dead-letter; circuit breaker -> fallback rule-only; Dockerfile + docker-compose; đo p50/p95 độ trễ CPU (ONNX chỉ khi độ trễ quá cao).
- Tay: ghi điều kiện đo độ trễ; chọn moderate-sau-khi-đăng và nêu đánh đổi.
- Xong khi: `docker compose up` -> POST nội dung độc hại -> có action, vào hàng đợi, moderator quyết định được.

### Tuần 4 (7-13/12): Vòng phản hồi + giao diện duyệt + khởi động newsfeed
- Vibecode: ghi quyết định moderator vào bảng nhãn; `make retrain` một lệnh; registry bằng bảng + checksum; shadow -> so test vàng -> promote; UI moderator Streamlit; dashboard cơ bản; bộ sinh dữ liệu mô phỏng newsfeed (người dùng, chủ đề, đồ thị bạn, impression/click/like/comment); feature (affinity, embedding, freshness, engagement), kiểm tra không rò rỉ tương lai.
- Tay: ghi rõ dữ liệu newsfeed là mô phỏng; bắt đầu viết chương thiết kế moderation.
- Xong khi: demo đăng bài -> ẩn/vào hàng đợi -> moderator duyệt -> nhãn vào dataset -> retrain chạy; dataset mô phỏng + feature sẵn sàng.

> **Trạng thái 2026-12-02:** xong slice 4.1-4.5 (xuất nhãn, retrain, promote/rollback, dữ liệu mô phỏng, feature); mốc cắt tuần 4 đã đạt. UI moderator (4.6) đã xong. Còn: strike (4.7, tùy chọn). Xem `docs/specs/sprint4_feedback_and_simulation.md`.

### Tuần 5 (14-20/12): Newsfeed LTR
- Vibecode: baseline không học (mới nhất, phổ biến, chỉ bạn bè); LightGBM LambdaMART chia theo thời gian; NDCG@10, MRR, Recall@K; ablation; Recommendation Service FastAPI + cache Redis + fallback theo thời gian; điểm độc hại làm tín hiệu demote.
- Tay: diễn giải giới hạn dữ liệu mô phỏng; tuỳ chọn thêm MovieLens.
- Xong khi: bảng LTR vs baseline + ablation, endpoint chạy.

> **Trạng thái 2026-12-03:** tuần 5 và phần mã tuần 6 đã xong (`docs/specs/sprint6_wrapup.md`). Còn việc tay: gold, duyệt rule, ngưỡng, nhận định, video.

> **Trạng thái 2026-12-05:** ngưỡng chọn trên ViHOS val (chưa phải gold), vá chuẩn hóa rule, đo gần-trùng và độ trễ lặp lại, scorer PhoBERT, nháp chương thực nghiệm. Gold vẫn chưa có: AI không tạo và không gán.

### Tuần 6 (21-27/12): Hoàn thiện + báo cáo + demo (có đệm)
- Vibecode: CI (lint + test + build + cổng chất lượng trên test vàng), model card + data card, sơ đồ Mermaid, script đo prevalence/proactive rate, script dựng bảng/biểu đồ từ `results/`.
- Tay: chương thực nghiệm (phân tích lỗi, hạn chế: domain shift, nhãn bán tự động của VOZ-HSD, dữ liệu mô phỏng), video demo dự phòng, bộ câu hỏi hội đồng.
- Xong khi: mọi con số trong báo cáo truy về một file trong `results/`.

## 4. Rủi ro
- GPU: train PhoBERT trên Colab T4, ~200k mẫu, max_len 128, checkpoint lưu Drive.
- Rò rỉ dữ liệu / AI bịa nguồn: test tự động; bắt AI nêu nguồn tải thật, bạn kiểm tra tay lần đầu.
- Domain shift VOZ -> mạng xã hội: luôn báo cáo kèm test vàng + adversarial.
- Gán nhãn tốn thời gian: giới hạn 300 câu (chờ chốt, xem trên), chia 2 người.
- Trễ tiến độ: dùng cổng cắt phạm vi ở mục 1.

## 5. Mốc kiểm tra
| Cuối tuần | Tiêu chí |
|---|---|
| 1 | số liệu PhoBERT + TF-IDF trên test ViHOS; test vàng v1 |
| 2 | pipeline đầy đủ có bảng so sánh, ngưỡng đã chọn |
| 3 | moderation end-to-end qua API + hàng đợi |
| 4 | vòng phản hồi + retrain; dataset newsfeed mô phỏng |
| 5 | newsfeed LTR + ablation |
| 6 | báo cáo + video demo, số liệu truy vết được |
