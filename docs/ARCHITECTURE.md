# Kiến trúc nền — Email-to-Jira AI Agent

Thiết kế trước triển khai, dựa trên PRD v1.0. Các tab “Chốt kỹ thuật” và “Building Agent” chưa có trong repository; quyết định dưới đây là mặc định có thể cấu hình.

```mermaid
flowchart TD
  A[JSONL / CLI / FastAPI] --> B[Normalize email]
  B --> C[T1: DistilBERT / baseline / demo]
  C -->|BUG_REPORT| D[T2: Ollama structured extraction]
  C -->|other| R[REJECT / REVIEW]
  D --> E[Exact evidence verifier]
  E --> F[T3: required rules + SetFit]
  F --> G[T4: BM25 + BGE + RRF + reranker]
  G --> H[Uncertainty Router]
  H --> I[Fast rules]
  H --> J[Ollama bounded agent: 3 iterations]
  J --> K[4 read-only tools]
  K --> J
  I --> L[H1–H9 guards]
  J --> L
  R --> M[PostgreSQL state + events]
  L --> M
  M --> N[CLI human review: approve / edit / decline]
  N --> O[Revalidate + optimistic concurrency]
  O --> P[Atomic idempotent JSON mock Jira]
  P --> Q[Read-back verification + audit JSONL]
```

## Ranh giới module

- `schemas.py`: shared state Pydantic, schema dùng chung runtime và training.
- `llm.py`: cổng duy nhất gọi Ollama native `/api/chat`, JSON schema, thinking, model/adapter alias. Không tự chuyển sang model khác khi lỗi.
- `tasks.py`: clean, T1/T2/T3, evidence; ML được nạp khi dùng. Intent chính dùng DistilBERT đã train; baseline LR hoặc demo phải chọn rõ.
- `retrieval.py`: BM25; production hybrid BGE + RRF top-20 + cross-encoder top-5. Điểm duplicate là sigmoid(logit) cho reranker một nhãn. Không dùng ngưỡng hybrid cho baseline nếu chưa hiệu chỉnh.
- `agent.py`: router, fast path, agent loop và registry chỉ 4 tool. Tool không có quyền tạo ticket. Email, nội dung issue và kết quả tool đều là dữ liệu không tin cậy.
- `service.py`: orchestration, approve/edit/decline, tạo ticket có guard riêng. Lỗi model/retrieval chuyển REVIEW, không fallback thành CREATE.
- `storage.py`: SQLAlchemy state có revision, approval bám revision; events trong cùng transaction. JSONL là bản xuất audit, DB là nguồn sự thật. Mock Jira dùng file lock, atomic replace và idempotency key; crash giữa JSON và DB có thể retry để reconcile.
- `cli.py`, `api.py`: adapter giao diện; API dùng bearer token từ `.env`, bind localhost mặc định. CLI phục vụ triager cục bộ.

## Lưu trữ và triển khai

Chọn PostgreSQL (không cần MongoDB): shared state JSON, revision và audit event quan hệ. Docker Compose dựng DB + API. SQLite là chế độ chạy thử cục bộ không cần Docker; không phải cấu hình production. Mock Jira vẫn là JSON theo PRD. Không kết nối mailbox/Jira thật và không gửi email.

Training chạy riêng trên notebook, xuất model vào `artifacts/<task>/`; không train khi khởi động API. Mỗi nhóm T1–T4 có baseline, model chính, eval; T5 có ablation router và đánh giá lặp 3 seed. T2 LoRA chạy GPU; merge/export GGUF bằng công cụ phù hợp kiến trúc trước khi import Ollama. Không giả định Ollama đọc trực tiếp PEFT adapter của mọi kiến trúc.

## Invariant

1. CREATE chỉ khi BUG_REPORT, các trường bắt buộc STATED và đủ quote hợp lệ, duplicate đã kiểm tra, project/type/priority hợp lệ.
2. Priority luôn INFERRED có reason; các trường bắt buộc không được tự bịa dưới nhãn INFERRED.
3. Quyết định do LLM không được ghi approval hay Jira; mọi approval từ reviewer tường minh, sửa draft phải kiểm lại.
4. Duplicate TRUE phải có xác nhận không trùng, kể cả reviewer override REVIEW. REJECT không được approve để tạo bug.
5. Hỏng schema, quá 3 vòng, tool ngoài allowlist, lỗi model đều REVIEW.
6. Cùng email ID mà nội dung khác bị từ chối; retry cùng nội dung trả state đã lưu.
7. Audit trong DB có toàn bộ state và config digest; log export có thể dựng lại từ DB. Không coi file JSONL là nguồn duy nhất.

## Training và dữ liệu

Thứ tự: import/prepare → [T1, T2, T3, T4] → T5. Split theo `cluster_id`; tách train/dev/test trước khi train, kiểm không giao cluster/source issue. Kho retrieval theo cutoff từng email, loại source issue và issue từ thời điểm đó trở đi. Benchmark test chỉ chạy khi explicit unlock; threshold chỉnh dev, hiện chưa calibrated. Bộ demo nhỏ không đại diện benchmark 200 email.

## Phạm vi xác minh

Unit/integration test dùng fake LLM xác minh guards, tool loop, idempotency và API. Chỉ tuyên bố hoạt động Ollama/Postgres khi chạy được dịch vụ thực. Không tự tải dữ liệu/model nhiều GB hoặc tuyên bố metric khi chưa training.
