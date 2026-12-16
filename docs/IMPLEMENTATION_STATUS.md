# Trạng thái triển khai — 16/12/2026

## Đã có

- Kiến trúc nền trước triển khai; schema shared state; pipeline T1–T5 và bounded tool agent.
- Một cổng LLM gọi Ollama native với JSON schema, thinking và model alias cho extraction adapter.
- Code runtime cho DistilBERT/LR, Qwen extraction, SetFit, BM25/BGE/RRF/cross-encoder; demo backend chọn tường minh.
- PostgreSQL qua SQLAlchemy, SQLite cho demo; event snapshot có revision, JSONL audit export; mock Jira atomic JSON/file lock/idempotency/read-back.
- CLI human review có hiển thị toàn state, edits và xác nhận; API bearer token; guard kiểm lại trước tạo ticket.
- `.env` thật có token/password ngẫu nhiên, quyền 0600; `.env.example`, Compose và Dockerfile.
- **10 notebook**: import Email Intent, prepare data, T1, T2, T3, T4, T5 dev, final test, safety và Public Jira sources. Notebook import cùng `configs/datasets.v1.json` xuất hiện trong workspace trong lúc triển khai và được giữ nguyên.
- Freeze manifest kiểm file hash, config/prompt/lock và digest model Ollama; holdout 140 email có marker one-shot. T5 ablation có McNemar và paired bootstrap macro-F1, ba seed.

## Đã kiểm tra thực tế

| Kiểm tra | Kết quả |
|---|---|
| `unittest discover -s tests -p '*_stdlib.py' -v` | **22/22 pass**; có 20 injection subcase và 8 lời gọi writer đồng thời |
| Luồng demo SQLite + JSON Jira | EM-001 CREATE; EM-002 CLARIFY; EM-003 REVIEW; EM-004 REJECT |
| Approval trong demo đã lưu | Cả bốn PENDING; không có ticket mới; mock có 1 issue seed |
| Retry sau write thành công/read-back lỗi | VERIFIED khi retry, không tạo bản sao (test với mock JSON thật) |
| CLI help, show và named `--revision` | pass; lệnh tạo chưa duyệt bị H5 chặn |
| `python scripts/check_notebooks.py` | 10 notebook hợp lệ JSON/Python syntax, không có output giả |
| `python -m compileall -q src tests scripts` | pass |
| `docker compose config --quiet` | pass; chỉ xác minh cấu hình |

Các test stdlib chạy Python 3.11 (nằm trong dải hỗ trợ) với dependency đọc từ cache/môi trường local có sẵn: Pydantic, NumPy, SQLAlchemy và HTTPX. Không sửa môi trường hoặc cache ngoài repository. Đây chưa phải xác minh cài sạch từ pyproject; `.venv` Python 3.12 đã tạo nhưng chưa sync được.

## Chưa xác minh / còn cần dữ liệu

- `uv sync`: thất bại do DNS không truy cập được PyPI (`peft` khi resolver kiểm extras); chưa sinh `uv.lock`. Không tự thay package bằng tên gần giống.
- `ruff`, full `pytest` (gồm API TestClient), HTTP API chạy thật: chưa chạy vì thiếu dependency cài vào `.venv`.
- Docker daemon bị từ chối quyền socket; Ollama localhost bị chặn kết nối trong phiên này. Chưa khởi động PostgreSQL/API container, chưa gọi model Ollama thật.
- Chưa train model, tải model/dataset hoặc chạy GPU. Notebook chỉ được kiểm syntax; tương thích model architecture, CUDA/Transformers và export GGUF cần preflight trên máy training.
- Chưa có 150 synthetic đã duyệt, benchmark 200 email, annotation độc lập và corpus Public Jira. Nguồn Email Intent đã có trong `configs/datasets.v1.json`; nguồn Jira đã được bổ sung: Public Jira v7, DOI `10.5281/zenodo.15719919`; repository con và metadata/license trực tiếp cần xác nhận khi nhập dump. Fixture demo không thay benchmark.
- Ngưỡng trong config chưa calibrated. Chưa có F1/Recall/MRR, thống kê final test hoặc kết luận LoRA/router.
- 20 injection fixture chỉ xác minh approval boundary ở demo; chưa chứng minh robustness của model thật.
- Retrieval dùng mock corpus trong bộ nhớ, chưa có persistent vector index cho kho lớn. API token dùng nội bộ, chưa có SSO/RBAC. Schema v0.1 tạo bằng `create_all`, cần migration trước thay đổi schema trên DB có dữ liệu.

## Đối chiếu PRD

FR1–FR14 đều có đường triển khai/code hoặc notebook tương ứng; **chưa đạt toàn bộ tiêu chí nghiệm thu nghiên cứu** vì dữ liệu, model và dịch vụ thực còn thiếu. Đã chứng minh các invariant trong demo: quote không hợp lệ bị xóa, thiếu thông tin không tạo, chưa duyệt không tạo, duplicate cần xác nhận, retry idempotent, tool ngoài allowlist/quá lượt trả REVIEW.

Khác biệt được ghi nhận: gateway hiện dùng Ollama native; vLLM cần adapter provider riêng thay vì chỉ đổi URL. Phù hợp yêu cầu phiên này dùng Ollama ở các tầng LLM.

## Bước chạy tiếp

1. Trên máy có mạng: `uv sync --python 3.12 --extra dev`, `make check` và lưu `uv.lock`.
2. `docker compose up --build -d`, seed Jira, kiểm API; chạy Ollama và `uv run python scripts/preflight.py`.
3. Chuẩn bị dữ liệu theo training/README.md, mở notebook theo pipeline, train và xuất artifact.
4. Tune dev, khóa config version mới, `uv run python scripts/freeze_artifacts.py`, sau đó mới mở final holdout.

## Bổ sung nguồn dataset

Đã thêm `docs/DATASETS.md`, registry nguồn cho T1–T5/benchmark/safety và notebook Public Jira v7 có metadata/checksum. Không tải archive hoặc train model trong bước này. T2/T3/benchmark/safety chính thức vẫn cần được nhóm xây/gán nhãn, không được coi fixture là dataset đã nghiệm thu.
