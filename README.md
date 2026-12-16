# Email-to-Jira AI Agent

Triển khai từ [PRD](<EMAIL-TO-WORKFLOW AUTOMATION AGENT PRD.md>): đọc email JSONL → trích xuất có bằng chứng → kiểm thông tin và trùng → AI Agent đề xuất → người duyệt → mock Jira. Các tầng LLM gọi **Ollama** cục bộ. Không gửi email, không kết nối Jira thật.

Nguồn dataset cho T1–T5 và safety: [docs/DATASETS.md](docs/DATASETS.md); registry nằm trong [configs/datasets.v1.json](configs/datasets.v1.json). Có notebook import Email Intent và lấy metadata/checksum Public Jira v7.

Thiết kế nền nằm trong [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Agent là vòng lặp chọn tool có shared state, giới hạn 3 lượt và 4 tool chỉ đọc; thao tác ghi Jira được bảo vệ riêng bằng approval, kiểm schema, allowlist và idempotency.

## Cấu trúc

```text
configs/                 ngưỡng, seed, model, allowlist có version
prompts/                 prompt extraction và agent
src/email_agent/         schema, T1–T5, Ollama, storage, API, CLI
training/
  00_data/               chuẩn hóa, chống leakage, manifest split
  01_t1_intent/          TF-IDF/LR và DistilBERT
  02_t2_extraction/      Qwen3.5 LoRA; merge/export/import Ollama
  03_t3_completeness/    rules và SetFit
  04_t4_duplicates/      BM25, BGE, RRF, fine-tune cross-encoder
  05_t5_agent_eval/      router ablation; final holdout
  06_safety/             20 injection smoke cases, không duyệt
data/demo/              4 quyết định + 20 injection fixtures
 tests/                  guard, API, concurrency, evidence, leakage
 compose.yaml            PostgreSQL 16 + API
 .env.example            cấu hình mẫu; .env thật đã được tạo riêng
```

## Chạy demo cục bộ

Yêu cầu Python 3.12 và uv. Chạy từ thư mục gốc repo. `.env` đã được tạo với token/password ngẫu nhiên, quyền `0600`, được ignore. Nếu clone sang máy khác: `cp .env.example .env`, thay token/password trước khi bật API.

```bash
uv sync --python 3.12 --extra dev
uv run email-agent seed-jira
uv run email-agent ingestdata/demo/emails.jsonl
uv run email-agent show EM-001
```

Kết quả dự kiến trên mock Jira mới: EM-001 CREATE, EM-002 CLARIFY, EM-003 REVIEW vì trùng, EM-004 REJECT. Chạy ingest lại trả state đã lưu. `seed-jira` cố ý từ chối ghi đè file đã có.

**Demo dùng luật và parser fixture**, không coi là kết quả model NLP. `RUNTIME_MODE=demo` không gọi LLM và sẽ REVIEW khi cần reasoning. Chạy thật cần các model đã train và chuyển `RUNTIME_MODE=model`.

Người duyệt xem toàn bộ email, quote và ứng viên trước khi xác nhận:

```bash
uv run email-agent review EM-001 --reviewer triager --revision 1
# Lệnh trên hiển thị state và hỏi xác nhận; ghi approval, chưa tạo ticket.
uv run email-agent create-ticket EM-001 --revision 2
uv run email-agent export-audit .runtime/exported-audit.jsonl
```

Revision phải khớp state mới nhất. Sửa draft: thêm `--edits path/to/edits.json`; JSON chứa tên trường → `{value, quote, status, reason}` theo schema, quote phải tồn tại trong email. Sửa xong hệ thống chạy lại evidence, completeness và duplicate. Xác nhận không trùng: `--confirm-not-duplicate`. Từ chối: `--action decline`. Không thể sửa draft sau khi đã bắt đầu tạo ticket; retry bằng revision mới nhất để reconcile.

## Ollama và model thật

```bash
ollama serve
# Terminal khác:
ollama pull qwen3.5:4b
uv sync --extra dev --extra ml
uv run python scripts/preflight.py
```

Sau training, đặt `RUNTIME_MODE=model`; giữ `INTENT_BACKEND=distilbert`, `RETRIEVAL_BACKEND=hybrid`. Artifact phải nằm ở đường dẫn trong `configs/pipeline.v1.json`. Có thể chọn `INTENT_BACKEND=baseline` để kiểm tra LR rõ ràng. T3 model mode yêu cầu SetFit. Lỗi/missing model chuyển REVIEW và ghi lỗi; không tự dùng demo để thay model thật.

T2 base dùng `qwen3.5:4b`. Sau khi train LoRA, merge và convert GGUF phù hợp kiến trúc rồi import alias vào Ollama, đặt `OLLAMA_EXTRACTION_MODEL=email-bug-extractor`. Không giả định Ollama nạp thẳng mọi PEFT adapter. Native Ollama `/api/chat` hỗ trợ `format` JSON schema và `think`; gateway dùng hai trường này. Tham khảo [Ollama chat API](https://docs.ollama.com/api/chat), [Qwen3.5:4b](https://ollama.com/library/qwen3.5:4b) và [model card Qwen](https://huggingface.co/Qwen/Qwen3.5-4B).

Repo hiện dùng Ollama native; đổi sang vLLM cần thêm provider adapter trong gateway, không chỉ đổi URL vì hai API khác nhau. Đây là khác biệt có chủ ý so với kỳ vọng đổi URL trong PRD, theo yêu cầu dùng Ollama ở phiên này.

## PostgreSQL và API

```bash
docker compose up --build -d
# Seed JSON mock Jira trong volume của API:
docker compose exec api email-agent seed-jira
```

API: `http://127.0.0.1:8000/docs`. PostgreSQL lưu state, revision và audit events; mock Jira/audit JSONL nằm trong volume riêng. Ollama chạy trên host, API dùng `host.docker.internal`. Chế độ model trong Docker cần đặt `INSTALL_TARGET=.[ml]` trong `.env` rồi build lại; mount `artifacts/` đã có checkpoint.

Chạy API bằng SQLite để thử nhanh: `uv run uvicorn email_agent.api:app --host 127.0.0.1 --port 8000`. Tất cả endpoint dữ liệu cần `Authorization: Bearer <API_TOKEN trong .env>`; chỉ `/health` không cần token.

| Endpoint | Công dụng |
|---|---|
| `POST /emails` | nhận 1 email, chỉ xử lý/đề xuất |
| `GET /runs`, `GET /runs/{id}` | xem state và revision |
| `POST /runs/{id}/review` | reviewer, revision, action, edits, confirmed_not_duplicate |
| `POST /runs/{id}/ticket` | revision; tạo khi approval đã lưu |

API token dành cho demo nội bộ; trường reviewer là danh tính khai báo. Nếu triển khai nhiều người dùng cần thêm SSO/RBAC, danh tính từ session và migration DB. `create_all` hiện chỉ khởi tạo schema v0.1, không tự migrate dữ liệu khi schema đổi.

## Training và kiểm thử

Xem [training/README.md](training/README.md) để biết hợp đồng dữ liệu và thứ tự notebook. Cài môi trường: `uv sync --extra dev --extra ml --extra training`; GPU Linux thêm `--extra gpu`. Mở `uv run jupyter lab`. Train xuất artifact, không tự push lên Hub. T2 dùng notebook GPU riêng; không train trong API. Qwen3.5 cần bản Transformers hỗ trợ kiến trúc `qwen3_5`.

```bash
make check
# Gồm ruff, pytest, kiểm syntax notebook; không tải model khi test.
```

Test dùng LLM giả lập cho tool loop, không thay thế kiểm thử Ollama thật. Chạy `scripts/preflight.py` trên máy có PostgreSQL/Ollama để xác minh dependency thực. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) ghi kết quả kiểm tra của phiên triển khai.

Chưa có dataset/model trong repo: cần chuẩn bị dữ liệu công khai có license, 150 synthetic đã duyệt, benchmark 60 dev/140 test và annotation 20 injection chính thức. File demo chỉ dùng smoke test. Ngưỡng hiện **uncalibrated**, chưa có macro-F1/Recall/MRR hoặc kết luận LoRA/router. Cần khóa dependency sau khi resolve thành công (`uv.lock` chưa tạo được trong môi trường không có mạng).

Retrieval hiện phù hợp mock corpus nhỏ, tải corpus JSON và tính BM25 trong bộ nhớ; chưa phải chỉ mục phục vụ kho Jira lớn. Với dữ liệu lớn cần precompute embeddings và index theo snapshot/cutoff. Approval và JSON writer sử dụng optimistic revision/file lock; audit DB là nguồn sự thật, export JSONL dựng lại được nếu ghi file bị gián đoạn.
