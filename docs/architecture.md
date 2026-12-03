# Kiến trúc

Sơ đồ mô tả đúng mã hiện có. Phần chưa có được ghi ở cuối.

## Kiểm duyệt: luồng online
```mermaid
flowchart LR
  B[Backend mạng xã hội] -->|POST /moderate, /events| API[FastAPI]
  API --> S[ModerationService]
  S --> SC[Scorer: TF-IDF + temperature]
  S --> R[Rule YAML]
  S --> E[DecisionEngine]
  SC -. lỗi / quá hạn / breaker mở .-> F[Fallback rule-only]
  S --> DB[(SQLite: case, quyết định, job, review, strike, kháng nghị, báo cáo)]
  W[Worker nền] --> DB
  W -->|chấm lại| S
  UI[Giao diện duyệt Streamlit] -->|token| API
  B -->|kháng nghị, báo cáo| API
```

## Quyết định
```mermaid
flowchart TD
  T[Văn bản] --> N[normalize_text như lúc train] --> P[P độc hại đã hiệu chỉnh]
  T --> RH[Rule hit]
  RH --> L{Có rule?}
  L -->|có| L1[Nhãn nặng nhất trong hit]
  L -->|không| L2[OFFENSIVE nếu p >= low, ngược lại CLEAN]
  L1 --> Z[Vùng theo ngưỡng của nhãn]
  L2 --> Z
  P --> Z
  Z --> A[Hành động theo ladder trong policy.yaml]
  A --> C{Ngưỡng còn placeholder và REMOVE?}
  C -->|đúng| RV[REVIEW]
  C -->|sai| OK[Giữ nguyên]
```

## Vòng phản hồi
```mermaid
flowchart LR
  Q[Hàng đợi] --> RV[Moderator duyệt] --> X[export_labels: lọc trùng val/test/gold]
  X --> RT[retrain: chỉ thêm vào train] --> BU[Gói ứng viên + checksum]
  BU --> G{Cổng: gold_dev, chưa có thì val}
  G -->|người chạy promote --yes| AC[active.json] --> SV[Service nạp khi khởi động]
  AC -->|rollback| BU
```

## Đánh giá kiểm duyệt
```mermaid
flowchart LR
  V[ViHOS] --> SP[make_splits, không rò rỉ] --> TR[TF-IDF / PhoBERT] --> RES[results/*.json]
  GOLD[Test vàng do người gán] --> EG[eval_gold, threshold_report] --> RES
  RES --> CMP[comparison.md, report/]
```

## Newsfeed (dữ liệu MÔ PHỎNG)
```mermaid
flowchart LR
  SIM[Bộ sinh, biến ẩn lưu riêng] --> OBS[Bảng quan sát] --> FS[FeatureState point-in-time]
  FS --> OFF[Offline: split theo thời gian] --> LTR[LambdaMART] --> SIMRES[results/simulated]
  FS --> RS[Recommendation Service /rank]
  LTR --> RS
  MOD[Hành động kiểm duyệt của bài] --> RS
```

## Chưa có trong mã
- PhoBERT trong service (chỉ có số offline).
- Backend mạng xã hội thật; xác thực người dùng cuối; mỗi moderator một danh tính.
- Postgres, Redis, Kafka, ONNX (đã cắt).
- Ảnh/video.
