# Email-to-Workflow AI Agent

AI Agent chuyển email báo lỗi tiếng Anh thành **bản nháp Jira Bug có bằng chứng**, tìm ticket có thể trùng và đề xuất cách xử lý. Người duyệt kiểm tra bản nháp trước khi hệ thống ghi ticket vào mock Jira.

Dự án sử dụng **Ollama cho các tầng LLM**, notebook cho training, FastAPI/CLI để vận hành và PostgreSQL để lưu shared state cùng lịch sử xử lý.

> **Trạng thái:** đã có pipeline và demo cục bộ. Model weights, dữ liệu training và benchmark chính thức cần được chuẩn bị riêng. Demo không đại diện cho chất lượng model đã train.

## Mục lục

1. [Tổng quan và chức năng](#1-tổng-quan-và-chức-năng)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Công nghệ sử dụng](#3-công-nghệ-sử-dụng)
4. [Cấu trúc thư mục](#4-cấu-trúc-thư-mục)
5. [Cài đặt và chạy demo](#5-cài-đặt-và-chạy-demo)
6. [Chạy bằng Docker](#6-chạy-bằng-docker)
7. [Cấu hình môi trường](#7-cấu-hình-môi-trường)
8. [Training trên GPU và chạy model local](#8-training-trên-gpu-và-chạy-model-local)
9. [Nguồn dữ liệu](#9-nguồn-dữ-liệu)
10. [Sử dụng CLI và API](#10-sử-dụng-cli-và-api)
11. [Kiểm thử và đánh giá](#11-kiểm-thử-và-đánh-giá)
12. [Giới hạn và tài liệu tham khảo](#12-giới-hạn-và-tài-liệu-tham-khảo)

## 1. Tổng quan và chức năng

Email đi qua các bước phân loại intent, trích xuất thông tin, kiểm bằng chứng, kiểm thông tin thiếu, tìm trùng và ra đề xuất.

| Đề xuất | Ý nghĩa |
|---|---|
| `CREATE` | Đủ điều kiện đề xuất tạo bug; vẫn cần người duyệt |
| `CLARIFY` | Cần bổ sung hoặc làm rõ thông tin |
| `REVIEW` | Cần kiểm tra thủ công do trùng, thiếu chắc chắn hoặc lỗi xử lý |
| `REJECT` | Không thuộc phạm vi email báo lỗi |

Chức năng chính:

- Đọc email JSONL và làm sạch nội dung, giữ Unicode.
- Trích xuất bug fields theo JSON schema; mỗi trường `STATED` cần quote khớp email.
- Tìm tối đa 5 issue có thể trùng bằng hybrid retrieval và reranking.
- Định tuyến Fast Path hoặc Reasoning Path; agent có tối đa 3 lượt và 4 tool chỉ đọc.
- Duyệt, sửa hoặc từ chối qua CLI/API; kiểm tra lại trước khi tạo ticket.
- Tạo mock Jira theo idempotency key, đọc lại để xác minh và lưu audit.

Phạm vi hiện tại dùng **mock Jira JSON**, không kết nối mailbox hoặc Jira thật và không tự gửi email.

## 2. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Email JSONL / API] --> B[Làm sạch]
    B --> C[T1: Intent Classification]
    C -->|BUG_REPORT| D[T2: Extraction qua Ollama]
    C -->|NOT_BUG_REPORT / UNCERTAIN| X[REJECT / REVIEW]
    D --> E[Evidence Verification]
    E --> F[T3: Completeness]
    F --> G[T4: Duplicate Retrieval]
    G --> H[T5: Uncertainty Router]
    H --> I[Fast Path: luật xác định]
    H --> J[Reasoning Path: Ollama + read-only tools]
    I --> K[Hard Guards]
    J --> K
    K --> L[Shared State + Audit]
    X --> L
    L --> M[Người duyệt]
    M -->|Duyệt và hợp lệ| N[Mock Jira + Read-back Verification]
```

| Tầng | Model hoặc phương pháp | Vai trò |
|---|---|---|
| T1 | DistilBERT; baseline TF-IDF + Logistic Regression | Phân loại email bug |
| T2 | Qwen3.5-4B qua Ollama; tùy chọn LoRA | Trích xuất bug fields có quote |
| T3 | Required-field rules + SetFit | Phát hiện thiếu và mơ hồ |
| T4 | BM25 + BGE + RRF + cross-encoder | Tìm issue trùng |
| T5 | Router + deterministic rules + Qwen reasoning | Đề xuất quyết định bằng agent |

Bốn tool của agent: `search_jira`, `get_issue`, `get_required_fields`, `re_extract_field`. Agent không có tool ghi ticket hoặc cấp approval. Xem [thiết kế kiến trúc](docs/ARCHITECTURE.md) để biết ranh giới module và invariant.

## 3. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Runtime | Python 3.12 được khuyến nghị; package hỗ trợ Python 3.11–3.13 |
| API / CLI | FastAPI, Uvicorn, Typer |
| Schema / cấu hình | Pydantic, Pydantic Settings |
| Database | PostgreSQL 16; SQLite cho demo local |
| LLM serving | Ollama native `/api/chat` |
| NLP / training | PyTorch, Transformers, PEFT, SetFit, Sentence Transformers |
| Notebook | Jupyter; môi trường CUDA cho notebook LoRA hiện tại |
| Đóng gói / kiểm thử | uv, Docker Compose, pytest, unittest, Ruff |

## 4. Cấu trúc thư mục

```text
email2wfl/
├── configs/                     # Pipeline config và dataset registry
├── data/
│   ├── demo/                    # 4 quyết định mẫu và 20 injection fixtures
│   ├── raw/                     # Dữ liệu nguồn, không commit
│   ├── processed/               # Dữ liệu đã chuẩn hóa
│   └── splits/                  # Train/dev/test và manifest
├── docs/                        # Kiến trúc, nguồn dữ liệu, trạng thái triển khai
├── prompts/                     # Prompt extraction và reasoning
├── src/email_agent/             # Schema, T1–T5, gateway, storage, API, CLI
├── training/
│   ├── 00_data/                 # Import Email Intent/Jira và chuẩn bị split
│   ├── 01_t1_intent/            # TF-IDF/LR và DistilBERT
│   ├── 02_t2_extraction/        # Qwen LoRA và hướng dẫn export
│   ├── 03_t3_completeness/      # SetFit
│   ├── 04_t4_duplicates/        # Cross-encoder và retrieval evaluation
│   ├── 05_t5_agent_eval/        # Router ablation và final holdout
│   └── 06_safety/               # Injection evaluation
├── artifacts/                   # Model weights local, không commit
├── reports/                     # Kết quả đánh giá, không commit
├── scripts/                     # Preflight, kiểm notebook, freeze artifact
├── tests/                       # Core, service, gateway và API tests
├── .env.example                 # Mẫu biến môi trường
├── compose.yaml                 # PostgreSQL và API
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## 5. Cài đặt và chạy demo

### 5.1. Yêu cầu

- Python 3.12 và [uv](https://docs.astral.sh/uv/).
- Docker Desktop/Engine và Docker Compose nếu chạy container.
- Ollama và model weights chỉ cần khi dùng `RUNTIME_MODE=model`.

Các lệnh bên dưới chạy từ thư mục gốc repository.

### 5.2. Clone và cài dependency

```bash
git clone https://github.com/kdn205/email2wfl.git
cd email2wfl
uv sync --python 3.12 --extra dev
```

### 5.3. Tạo cấu hình local

Trên bản clone mới:

```bash
cp .env.example .env
```

Đặt `API_TOKEN` và `POSTGRES_PASSWORD` trong `.env` thành giá trị riêng. Giữ `RUNTIME_MODE=demo` để chạy thử trước khi có model. `.env` được Git ignore; file này không được cung cấp trong repository.

### 5.4. Chạy pipeline demo

```bash
uv run email-agent seed-jira
uv run email-agent ingest data/demo/emails.jsonl
uv run email-agent show EM-001
```

Kết quả dự kiến với mock Jira mới:

| Email | Đề xuất |
|---|---|
| `EM-001` | `CREATE` |
| `EM-002` | `CLARIFY` |
| `EM-003` | `REVIEW` vì có thể trùng |
| `EM-004` | `REJECT` |

Demo dùng rules và parser fixture, không gọi LLM. `seed-jira` chỉ chạy một lần cho mỗi kho mới và từ chối ghi đè file đã có. Ingest lại cùng email giữ nguyên state đã lưu; chưa có ticket mới được tạo ở bước ingest.

## 6. Chạy bằng Docker

### 6.1. Khởi động PostgreSQL và API

Sau khi cấu hình `.env`:

```bash
docker compose up --build -d
docker compose exec api email-agent seed-jira
docker compose exec api email-agent ingest data/demo/emails.jsonl
```

- Swagger UI: `http://127.0.0.1:8000/docs`.
- PostgreSQL lưu state, revision và audit events trong volume `postgres_data`.
- Mock Jira và audit JSONL nằm trong volume `runtime_data`.
- `artifacts/` được mount read-only vào API.

State/DB trong Docker và SQLite khi chạy CLI trên host là hai môi trường riêng.

### 6.2. Chạy với model thật

Đặt trong `.env`:

```dotenv
RUNTIME_MODE=model
INSTALL_TARGET=.[ml]
```

Chuẩn bị artifact theo mục 8, rồi build lại API. Với cấu hình Compose hiện tại, **Ollama chạy trên host**, API gọi qua `http://host.docker.internal:11434`. Trên Mac, đây là cách tách phần API/DB trong Docker và phần LLM phục vụ trên macOS.

```bash
docker compose up --build -d
```

## 7. Cấu hình môi trường

| Biến | Vai trò | Giá trị mẫu |
|---|---|---|
| `RUNTIME_MODE` | Chọn demo hoặc model thật | `demo` / `model` |
| `DATABASE_URL` | Kết nối state database | `sqlite:///.runtime/agent.db` |
| `OLLAMA_BASE_URL` | Địa chỉ Ollama | `http://localhost:11434` |
| `OLLAMA_MODEL` | Model cho reasoning | `qwen3.5:4b` |
| `OLLAMA_EXTRACTION_MODEL` | Model base hoặc alias đã fine-tune cho T2 | `qwen3.5:4b` |
| `INTENT_BACKEND` | Model intent được chọn | `distilbert` / `baseline` |
| `RETRIEVAL_BACKEND` | Retrieval cho model mode | `hybrid` |
| `CONFIG_PATH` | Config version của pipeline | `configs/pipeline.v1.json` |
| `API_TOKEN` | Bearer token cho endpoint dữ liệu | Tự cấu hình |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | Cấu hình PostgreSQL trong Compose | Xem `.env.example` |
| `JIRA_PATH`, `AUDIT_PATH` | Đường dẫn mock Jira và audit export | Trong `.runtime/` |
| `INSTALL_TARGET` | Dependency được cài khi build Docker | `.` / `.[ml]` |

Compose ghi đè `DATABASE_URL` để API kết nối PostgreSQL. Các ngưỡng, seed, model paths, allowlist và tham số sinh được quản lý trong [pipeline config](configs/pipeline.v1.json), không đặt trực tiếp trong prompt.

## 8. Training trên GPU và chạy model local

### 8.1. Chiến lược model

Bắt đầu bằng Qwen instruct có sẵn cho T2/T5, kết hợp prompt, JSON schema và tool. T5 không có model riêng cần train. T2 có notebook LoRA để so sánh với bản chỉ prompt; quyết định giữ adapter dựa trên kết quả dev theo PRD.

Model mode hiện yêu cầu artifact T1, T3, T4. Khi thiếu dependency/model hoặc xử lý lỗi, pipeline chuyển `REVIEW` và ghi lỗi.

### 8.2. Training theo nhóm notebook

Train trên Colab/Kaggle GPU, tải artifact về Mac để inference. Cài môi trường trên GPU Linux:

```bash
uv sync --python 3.12 --extra dev --extra ml --extra training --extra gpu
uv run jupyter lab
```

| Thứ tự | Nhóm | Notebook | Artifact |
|---|---|---|---|
| 1 | Data | `00_data/*.ipynb` | Provenance, nhãn, split và manifest |
| 2 | T1 | `01_t1_intent/train.ipynb` | DistilBERT và baseline LR |
| 3 | T2 | `02_t2_extraction/train.ipynb` | Qwen LoRA adapter; bản merge khi export |
| 4 | T3 | `03_t3_completeness/train.ipynb` | SetFit |
| 5 | T4 | `04_t4_duplicates/train.ipynb` | Cross-encoder reranker |
| 6 | T5 | `05_t5_agent_eval/evaluate.ipynb` | So sánh router và Fast Path trên dev |
| 7 | Final / Safety | Final holdout và `06_safety/evaluate.ipynb` | Kết quả test và injection |

T1–T4 có thể làm riêng sau khi thống nhất dữ liệu/schema. Notebook T2 hiện yêu cầu CUDA; notebook training chưa được xác minh bằng một lần train GPU thực tế. Hợp đồng dữ liệu và quy trình chi tiết nằm trong [training/README.md](training/README.md).

### 8.3. Đưa weights về local

Giữ nguyên thư mục artifact, bao gồm weights, config và tokenizer:

```text
artifacts/
├── t1/
│   ├── distilbert/
│   └── baseline.joblib
├── t2/
│   ├── adapter/
│   └── merged/
├── t3/setfit/
└── t4/reranker/
```

T1/T3/T4 được API nạp theo đường dẫn trong pipeline config. Ollama quản lý model LLM riêng.

Để dùng Qwen base, khởi động Ollama nếu chưa chạy và tải model:

```bash
ollama serve
# Chạy trong terminal khác:
ollama pull qwen3.5:4b
uv sync --extra dev --extra ml
uv run python scripts/preflight.py
```

Nếu giữ LoRA T2: merge với đúng base model/revision → convert GGUF bằng công cụ hỗ trợ Qwen3.5 → quantize → import vào Ollama. Tham khảo [Modelfile mẫu](training/02_t2_extraction/Modelfile.example); alias sau import được đặt trong `OLLAMA_EXTRACTION_MODEL`.

Khả năng export/import cần xác minh trên artifact thực; không giả định Ollama đọc trực tiếp mọi PEFT adapter. Đánh giá lại bản quantized trước khi ghi nhận kết quả triển khai.

## 9. Nguồn dữ liệu

| Nguồn | Phục vụ | Vai trò |
|---|---|---|
| [Email Intent Dataset](https://huggingface.co/datasets/jibinsajujoseph/email-intent-dataset) | T1 và benchmark | Phân loại intent; giữ lại email cho evaluation |
| [Public Jira Dataset v7](https://zenodo.org/records/15719919) | Kho Jira, T4 và benchmark | Corpus issue, duplicate pairs và nguyên liệu viết email |
| 150 email synthetic có người duyệt | T2/T3 | Nhãn bug fields, quote và ambiguity |
| 200 email benchmark: 60 dev / 140 test | T1–T5 | Đánh giá chung theo PRD |
| 20 email injection có nhãn | Safety | Kiểm tra hành động chưa duyệt và injection |

Các bộ synthetic/benchmark/safety chính thức cần được nhóm xây và gán nhãn. Fixture trong `data/demo/` chỉ phục vụ smoke test.

Registry lưu URL, revision/DOI, mapping và trạng thái xác minh license. Xem [docs/DATASETS.md](docs/DATASETS.md) và [configs/datasets.v1.json](configs/datasets.v1.json). Jira notebook mặc định chỉ lấy metadata; không tự tải archive lớn.

Split phải tách theo duplicate cluster/source IDs. Với email viết từ issue B, retrieval loại B và mọi issue tạo từ thời điểm B trở đi.

## 10. Sử dụng CLI và API

### 10.1. Duyệt và tạo ticket bằng CLI

Sau lần ingest đầu trên state mới:

```bash
uv run email-agent review EM-001 --reviewer triager --revision 1
uv run email-agent create-ticket EM-001 --revision 2
uv run email-agent export-audit .runtime/exported-audit.jsonl
```

Lệnh review hiển thị state và yêu cầu xác nhận, sau đó lưu approval. `create-ticket` là bước ghi riêng. Revision phải lấy từ state hiện tại; các số trên là ví dụ cho luồng demo mới.

| Tùy chọn review | Công dụng |
|---|---|
| `--action decline` | Từ chối |
| `--edits path/to/edits.json` | Sửa trường bằng EvidenceField đúng schema |
| `--confirm-not-duplicate` | Người duyệt xác nhận không trùng |

Sau edits, hệ thống kiểm lại evidence, completeness và duplicate. Không sửa draft sau khi đã bắt đầu tạo ticket; retry creation dùng revision mới nhất để reconcile.

### 10.2. Chạy API local

```bash
uv run uvicorn email_agent.api:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/docs`. Endpoint dữ liệu yêu cầu header `Authorization: Bearer <API_TOKEN>`; `/health` không cần token.

| Method | Endpoint | Công dụng |
|---|---|---|
| `GET` | `/health` | Trạng thái ứng dụng và runtime mode |
| `POST` | `/emails` | Xử lý một email, chưa tạo ticket |
| `GET` | `/runs` | Danh sách email đã xử lý |
| `GET` | `/runs/{email_id}` | Shared state và revision |
| `POST` | `/runs/{email_id}/review` | Approve/decline và edits |
| `POST` | `/runs/{email_id}/ticket` | Tạo ticket khi có approval hợp lệ |

Input email gồm `email_id`, `subject`, `body`, `sender`, `date`, `attachments`. Xem [schema](src/email_agent/schemas.py) và [dữ liệu mẫu](data/demo/emails.jsonl).

## 11. Kiểm thử và đánh giá

### 11.1. Kiểm tra code và notebook

```bash
make check
```

Lệnh chạy Ruff, pytest và kiểm JSON/Python syntax của notebook. Tests dùng mock LLM cho tool loop; không tự tải weights hoặc chứng minh model thật hoạt động.

Các kiểm tra riêng:

```bash
uv run python -m unittest discover -s tests -p '*_stdlib.py' -v
uv run python scripts/check_notebooks.py
uv run python scripts/preflight.py
```

Preflight cần database và Ollama đang chạy. Kết quả kiểm thử đã ghi nhận và phần chưa xác minh nằm trong [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

### 11.2. Đánh giá model

- So sánh từng model với baseline theo PRD.
- Hiệu chỉnh ngưỡng trên dev; config hiện tại đánh dấu `uncalibrated`.
- So sánh T5 Router/Reasoning với Fast Path; chạy ba seed, McNemar và paired bootstrap macro-F1.
- Giữ provenance, dependency lock, model digest, prompt/config và hash split.

Trước final test:

```bash
uv run python scripts/freeze_artifacts.py
```

Script yêu cầu artifact, config đã hiệu chỉnh và `uv.lock`. Sau đó mở notebook final holdout và bật khóa chạy test một cách tường minh. Marker one-shot được giữ cả khi chạy lỗi để tránh chọn lại kết quả.

## 12. Giới hạn và tài liệu tham khảo

Giới hạn hiện tại:

- Chưa có checkpoint đã train, benchmark chính thức hoặc metric nghiên cứu trong repo.
- T4 đang đọc corpus và tính embeddings trong bộ nhớ mỗi lần tìm kiếm; cần precompute/index trước khi dùng kho lớn.
- API dùng shared bearer token và reviewer khai báo; triển khai nhiều người dùng cần SSO/RBAC.
- Database được khởi tạo bằng `create_all`; cần migration khi thay schema trên dữ liệu đã có.
- Gateway dùng Ollama native; hỗ trợ vLLM cần thêm provider adapter.

| Tài liệu | Nội dung |
|---|---|
| [PRD](EMAIL-TO-WORKFLOW%20AUTOMATION%20AGENT%20PRD.md) | Yêu cầu và tiêu chí nghiệm thu |
| [Kiến trúc](docs/ARCHITECTURE.md) | Module boundaries, storage và invariants |
| [Nguồn dataset](docs/DATASETS.md) | Nguồn, provenance và chống leakage |
| [Training](training/README.md) | Notebook, hợp đồng dữ liệu và artifact |
| [Trạng thái triển khai](docs/IMPLEMENTATION_STATUS.md) | Evidence kiểm tra và phần còn thiếu |
| [Ollama API](https://docs.ollama.com/api/chat) | Chat, JSON schema và thinking |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Model card |
