# Spec Sprint 2 - Rule + calibration + decision engine

**Quyết định thiết kế (2026-11-15, REVIEW F-01/F-16):** mô hình học máy là **nhị phân** (P độc hại); nhãn HATE chỉ do **rule** và **gán tay trên gold** quyết định. Lý do: dữ liệu train có nhãn người gán (ViHOS) chỉ phân biệt có/không có span độc hại, không có OFFENSIVE vs HATE, và 6 tuần không đủ để gán một tập train 3 lớp.

Trạng thái (2026-12-02): **đã duyệt; slice 2.1-2.5 đã xong khung** (xem mục 7). Còn nợ: từ điển rule được người duyệt, ngưỡng chọn trên gold, fallback rule-only khi mô hình lỗi (Sprint 3).

## 1. Đầu vào và đầu ra
- Đầu vào mỗi nội dung: `text`, ngữ cảnh tài khoản (`is_new_account: bool`).
- Mô hình: `p_toxic` ∈ [0,1], **đã hiệu chỉnh** (temperature scaling trên tập val).
- Rule: danh sách hit `{rule_id, label, matched_span}` sau khi chuẩn hóa văn bản.
- Đầu ra: `Decision { action, label, zone, p_toxic, rule_hits[], thresholds_used, trace }`.

## 2. Thuật toán
1. Chuẩn hóa cho rule (xem mục 3). Lấy `p_toxic` từ mô hình, rule hit từ bộ rule.
2. **Nhãn**: nếu có rule hit (mọi nhãn, xem làm rõ ở mục 7, slice 2.3) → label = nhãn nặng nhất trong các hit; ngược lại nếu `p_toxic ≥ ngưỡng low của default_toxic_label` → `default_toxic_label` (OFFENSIVE); ngược lại → `CLEAN`.
3. **Vùng** (dùng ngưỡng của nhãn, `thresholds.yaml`): `p_toxic < low` → low; `low ≤ p_toxic < high` → mid; `p_toxic ≥ high` → high. Tài khoản mới: `high += delta_high` (đã validate `high > low`).
4. **Hành động**: `ladder[label][zone]` (`policy.yaml`). `CLEAN` luôn là `ALLOW`.
5. Ghi `trace` đủ để tái hiện: phiên bản mô hình, hash cấu hình, rule_id đã khớp, ngưỡng áp dụng.
- Một rule HATE hit với `p_toxic` thấp vẫn kích hoạt vùng low của HATE (DEMOTE): chấp nhận được vì DEMOTE rẻ và đảo ngược được. **Đây là lựa chọn chính sách của bạn**; nếu muốn chắc hơn thì đặt `ladder.HATE.low = LABEL`.
- Vì vùng tính trên `p_toxic`, trường hợp (CLEAN 0,45; OFFENSIVE 0,30; HATE 0,25) của mô hình 3 lớp không còn xảy ra: mô hình chỉ có một con số, P(độc hại) = 0,55.

## 3. Tầng rule (YAML, có whitelist)
- Chuẩn hóa riêng cho rule (trên `normalize_text` hiện có): kéo dài ký tự (đã có), bỏ dấu giả (`đ.m`, `d m`), leetspeak (`v1ệt` ...), zero-width (đã có), khoảng trắng chen giữa chữ.
- `configs/rules.yaml`: mỗi rule có `id`, `label`, `pattern` (từ/cụm, ranh giới từ), `note`. Whitelist có `id`, `pattern`, `reason` (ví dụ tên riêng, trích dẫn tin tức) chặn rule tương ứng.
- Cụm nhiều từ còn khớp khi viết liền hoặc bị tách từng chữ (token bằng pattern ghép liền, so cả khi `accent_insensitive`); pattern phải có >= 2 chữ cái; mention không bị xóa mặc định (`strip_mentions: false`) để leetspeak `@` giải mã được.
- Nhãn `HATE` chỉ gán cho rule nhắm nhóm/danh tính (giới, xu hướng, vùng miền, tôn giáo, dân tộc) hoặc đe dọa bạo lực, theo `docs/community_standards.md`.
- **Từ điển và whitelist do bạn duyệt** (việc tay): mã không tự quyết nội dung từ điển.

## 4. Hiệu chỉnh
- `src/moderation/calibrate.py`: temperature scaling một tham số trên logit nhị phân, fit trên **val**, không fit trên test hay gold.
- Báo cáo ECE trước/sau và reliability diagram (dữ liệu bin) qua `write_report`.
- Ràng buộc: hiệu chỉnh không đổi thứ tự xếp hạng (PR-AUC giữ nguyên).

## 5. Chọn ngưỡng (làm tay)
- Dựa trên PR curve của `p_toxic` trên **gold-dev**; đánh giá cuối trên **gold-test** (REVIEW F-04). Kết quả kèm khoảng tin cậy.
- Báo cáo precision/recall tại prevalence 1%, 5%, 10% (F-03), đặc biệt cho ngưỡng dẫn tới `REMOVE`.
- Ngưỡng trong `thresholds.yaml` hiện là placeholder.

## 6. Test hàng rào (viết trước khi code)
- Bảng quyết định đầy đủ: mọi (nhãn × vùng × tài khoản mới) khớp `ladder` và ngưỡng.
- Đơn điệu: `p_toxic` tăng thì hành động không giảm (cố định rule hit).
- CLEAN không bao giờ bị can thiệp; không có hành động nào ngoài `actions`.
- Rule hit + whitelist: whitelist chặn đúng rule; rule HATE nâng nhãn lên HATE kể cả khi `p_toxic` thấp.
- Tài khoản mới không bao giờ làm `high <= low`.
- `trace` đủ trường và tái hiện được cùng quyết định.
- `thresholds.yaml` thật được decision engine đọc qua `load_thresholds` (đóng R27 trong `docs/review_evidence/`).

## 7. Slice đề xuất (mỗi slice 2-4 giờ)
- 2.1 Chuẩn hóa cho rule + `configs/rules.yaml` + bộ khớp có whitelist + test. **Xong (2026-11-15):** `src/moderation/rules.py`, `configs/rules.yaml` (cố ý để trống, chờ bạn duyệt từ điển), 49 test. Hai góc nhìn `plain`/`joined`; khớp theo ranh giới từ; mặc định nhạy dấu; whitelist chặn khi chồng lên chỗ khớp. Giới hạn đã biết: chưa bắt chuỗi viết liền không dấu cách (`concho` khi pattern là `con cho`), chưa có homoglyph ngoài `leet_map`; chuỗi chữ cái đơn hợp pháp (`a b`) bị nối ở góc nhìn `joined` (dùng whitelist). Kiểm tra mutation: phá ranh giới từ, strip dấu, overlap whitelist đều bị test bắt.
- 2.2 Temperature scaling + ECE + reliability (dữ liệu bin) + test. **Xong (2026-11-15):** `src/moderation/calibrate.py`, `configs/calibration.yaml`, `scripts/calibrate.py tfidf|phobert`. Fit T trên val, báo cáo trước/sau trên val và test (NLL, Brier, ECE theo lớp dương và theo độ tin cậy, PR-AUC, accuracy@0,5, dữ liệu reliability). Kết quả TF-IDF: `results/calibration_tfidf_vihos.json`. PhoBERT: `train_phobert` lưu `logits.npz` (log-odds val/test) vào thư mục checkpoint; chạy `scripts/calibrate.py phobert` sau khi train đầy đủ trên Colab. Bất biến đã có test: không đổi PR-AUC/accuracy@0,5/thứ tự xếp hạng; T được cờ `at_bound` khi chạm biên. Lưu ý khi dùng: T < 1 nghĩa là mô hình thiếu tự tin (TF-IDF), T > 1 là quá tự tin.
- 2.3 `src/moderation/decision.py` + bảng test quyết định. **Xong (2026-11-15):** `DecisionEngine.decide(p_toxic, rule_hits, is_new_account, model_version)` và `decide_text(text, p_toxic, ruleset, ...)`; hàm thuần, kết quả `Decision` bất biến có `to_dict()` và `trace` (nguồn nhãn, phiên bản mô hình, hash cấu hình, rule_id, ô ladder). 70 test: bảng đầy đủ nhãn × vùng × tài khoản mới theo policy/thresholds thật, biên ngưỡng, đơn điệu theo p, tài khoản mới không bao giờ nới, thêm rule hit không bao giờ hạ hành động, CLEAN không bị can thiệp, trace tái hiện được quyết định; 12/12 mutation bị bắt.
  - **Làm rõ so với mục 2:** mọi rule hit đều quyết định nhãn (nặng nhất thắng), kể cả hit mang nhãn OFFENSIVE; với p thấp hit OFFENSIVE rơi vào vùng low và ladder cho `ALLOW`, nên không làm gắt thêm. Nhãn CLEAN báo `zone="low"`.
  - **Từ chối thay vì đoán:** `p_toxic` None/NaN/ngoài [0,1]/bool bị `ValueError`. Fallback rule-only khi mô hình lỗi chưa làm (Sprint 3, circuit breaker); khi làm cần quyết định chính sách vùng cho trường hợp không có p.
  - `validate_thresholds` thêm: `delta_high <= 0` và `default.high + delta > default.low`.
- 2.4 Bộ adversarial bán tự động (zero-width, kéo dài ký tự, bỏ dấu, leetspeak) và đo precision/recall tầng rule. **Xong (2026-11-15):** `src/moderation/adversarial.py` (12 kiểu biến đổi xác định theo seed), `src/moderation/rule_eval.py`, `configs/adversarial.yaml`, `scripts/eval_adversarial.py`, 119 test. Kết quả thật: `results/adversarial_models_vihos.json` (độ bền TF-IDF trên ViHOS test thật, thô và sau chuẩn hóa `joined`).
  - **Phép đo tìm ra và đã sửa hai lỗi của Slice 2.1** (đều thuộc các kiểu spec nêu tên): (1) cụm nhiều từ bị tách từng chữ (`q u ả b ó n g`) mất ranh giới từ, recall chỉ ~0,12 -> thêm khớp "đóng gói" (token bằng pattern viết liền); (2) leetspeak dùng `@` (`n@y`) bị xóa như mention trước khi giải mã -> `normalization.strip_mentions` mặc định `false` (hệ quả: `@ten` thành `aten`, tên người dùng ít gây khớp hơn nhưng tên chứa từ rule vẫn có thể bị xét; whitelist là lối thoát). Sau sửa, với từ điển giả vô hại, recall các kiểu `in_scope` = 1,0 trên nhiều seed và property test 150 ca ngẫu nhiên.
  - **Lỗ hổng đã biết (đo ra là sót, không giấu):** `accent_strip` (chỉ rule `accent_insensitive` bắt được), `inner_punct` (`x!yz`), `homoglyph` (chữ Kirin), `fullwidth`. Cách vá rẻ chưa làm, **cần bạn quyết định**: fullwidth -> NFKC; homoglyph -> bảng confusables; inner_punct -> thêm ký tự phân cách (đánh đổi: tăng dương tính giả).
  - **Giới hạn leet:** từ chỉ gồm chữ có trong `leet_map` (vd `tosa` -> `7054`) có thể thành toàn chữ số và cố ý không được giải mã (bảo vệ số thật). Rule nên có >= 1 chữ ngoài `leet_map`.
  - **Vệ sinh từ điển:** pattern < 2 chữ cái bị từ chối (`a` khớp mọi token đơn sinh ra khi tách chữ `n.a.y`; chính phép đo dương tính giả đã chỉ ra điều này).
  - **Tầng rule chưa đo thật:** `configs/rules.yaml` còn trống nên `scripts/eval_adversarial.py` bỏ qua phần rule và không ghi file nào cho phần đó. Khi có từ điển: `results/rules_vihos_test.json` (precision/recall trên ViHOS test thật) và `results/smoke/adversarial_rules_carriers.json` (câu dẫn tổng hợp nên thuộc smoke, không dùng làm số liệu báo cáo).
  - **Cách diễn giải quy tắc 2 (cần bạn xác nhận):** báo cáo độ bền mô hình ghi `synthetic=False` vì nguồn là văn bản ViHOS thật, chỉ biến đổi tự động có seed. Nếu bạn coi văn bản biến đổi là dữ liệu tổng hợp, đổi `synthetic` thành True trong `scripts/eval_adversarial.py` để nó vào `results/smoke/`.
- 2.5 Bảng so sánh rule / TF-IDF / PhoBERT / pipeline trên test ViHOS + gold-dev/test + adversarial (`scripts/compare.py` mở rộng). **Xong khung (2026-11-15), còn ô trống do thiếu dữ liệu:** `scripts/compare.py` + `configs/compare.yaml` dựng `results/comparison.md` gồm (1) hệ thống × tập, (2) precision theo prevalence 1/5/10% (ước tính có công thức, F-03), (3) độ bền adversarial thô và sau chuẩn hóa, (4) danh sách ô chưa có kèm lý do (tự biến mất khi file kết quả xuất hiện), phụ lục phẳng. Thêm `src/moderation/pipeline_eval.py` + `scripts/eval_pipeline.py` (TF-IDF → temperature scaling → rule → decision engine) ghi `results/pipeline_vihos_test.json` với hai mức gắn cờ: mọi hành động khác ALLOW, và REVIEW/REMOVE.
  - **Cảnh báo ngưỡng:** `configs/thresholds.yaml` có `status: placeholder`; bảng gắn ⚠ cho mọi hàng pipeline cho đến khi bạn đổi thành `chosen_on_gold` sau khi chọn ngưỡng trên gold.
  - **Quan sát từ số thật (chưa có rule):** mức "mọi hành động khác ALLOW" của pipeline trùng chính xác TF-IDF ở ngưỡng 0,5; `REMOVE` không bao giờ xảy ra vì cần rule HATE; ở mức REVIEW precision cao hơn nhiều nhưng recall thấp hơn.
  - **Ô còn trống:** Rule (từ điển trống), PhoBERT (chưa train GPU), mọi cột Gold (chưa gán). Gold cần thêm script đánh giá theo tập; tên file kỳ vọng đã khai trong `configs/compare.yaml`.

**Cập nhật 2026-12-05 (AI tự sửa theo yêu cầu người dùng, chưa được người duyệt):** đã vá `fullwidth` (NFKC), `homoglyph` (bảng chữ Kirin/Hy Lạp trong `configs/rules.yaml`) và `inner_punct` (chỉ góc nhìn `joined`, giữa hai chữ); còn lại `accent_strip` là lựa chọn chủ ý. Chỉ tầng rule được vá, mô hình TF-IDF thì không. Ngưỡng default/OFFENSIVE được chọn trên ViHOS val (`scripts/choose_thresholds.py`, `status: chosen_on_val`), chưa phải gold.

## 7b. Bản nháp từ điển rule (2026-11-15, AI soạn theo yêu cầu "tự điền")
`configs/rules.yaml` có 3 rule HATE (`khựa`, `bê đê`, `bắc kỳ`). Quy trình: ứng viên chọn bằng hiểu biết ngôn ngữ, giữ lại nếu precision cao theo **nhãn người gán** trên ViHOS train/val (`results/rule_evidence_vihos.json`, tập test không dùng để chọn); đo trên test **một lần** (`results/rules_vihos_test.json`): precision 0,90 (9 đúng, 1 sai), recall 1,1%. Nhận xét: (1) từ chửi thề/xúc phạm có precision cao nhất nhưng thuộc nhãn OFFENSIVE và **không đổi hành động nào** với policy hiện tại nên cố ý không đưa vào; (2) rule theo từ không hiểu ngữ cảnh: dương tính giả duy nhất trên test là một lời động viên dùng lại từ của cộng đồng ("Bê đê sống thật đi chị 3D"); (3) với rule HATE, pipeline lần đầu có `REMOVE` (7 câu, đều độc hại thật) vì HATE ở vùng high là REMOVE: **đây là quyết định chính sách của bạn**. Chưa được con người duyệt.

## 8. Điều cần bạn làm / quyết định
1. Duyệt danh sách nhãn rule và whitelist ban đầu (tôi chỉ đề xuất khung, không điền từ điển).
2. Chốt `ladder.HATE.low` (DEMOTE hay LABEL) và các ngưỡng cuối sau khi có gold.
3. Chốt kích thước gold và việc tách dev/test (spec Sprint 1, Slice 1.4).
4. Gold gán **3 nhãn** (CLEAN/OFFENSIVE/HATE): mô hình nhị phân đánh giá trên gold bằng cách gộp OFFENSIVE+HATE thành độc hại; riêng HATE đánh giá cho tầng rule.
