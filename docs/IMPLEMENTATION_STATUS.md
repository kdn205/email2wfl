# Trạng thái triển khai

## Chuyển nguồn dữ liệu sang Public Jira v7 — 30/12/2026

- Nguồn duy nhất cho T1–T5 và benchmark là Public Jira Dataset v7 (Zenodo `15719919`). Bỏ toàn bộ cấu hình và code Email Intent. Registry lên version 1.3.0. Các mục ngày 16–17/12 bên dưới là lịch sử, không còn mô tả nguồn hiện tại.
- `data_prep.py`: `import_public_jira` tải, kiểm checksum, restore và xuất JSONL; `check_jira_fields` báo cáo độ phủ trường; `prepare_jira_t1` gán nhãn theo issue type, bỏ markup, dedup, gom cụm và split theo thời gian 70/15/15; T4 và benchmark dùng lại cùng mốc ngày cắt. `scripts/train.py` có thêm bước `check-fields`.
- `read_jsonl`/`write_jsonl` dùng UTF-8 và chỉ tách dòng theo `\n`, vì text Jira có thể chứa ký tự U+2028.
- Notebook mục 00-import viết lại, chưa chạy; output Email Intent cũ đã xóa. Output cũ ở mục 00-prepare giữ nguyên nên `check_notebooks.py` vẫn fail như trước.
- Kiểm tra: 96/96 test pass (pytest, Python 3.12, Linux), chỉ dùng issue giả. Bước gọi MongoDB được thử với lệnh giả.
- **Chưa kiểm được:** license; layout dump và tên collection; các trường Jira có trong v7 hay không; import với dump thật. Chưa tải dump.
- **Chưa làm:** corpus mock Jira và cặp T4 từ bản xuất, email và nhãn T2/T3, benchmark, safety. PRD vẫn ghi Email Intent là nguồn T1/benchmark, cần nhóm cập nhật.

## Training bám PRD, chạy task độc lập — 17/12/2026

- Gộp hyperparameter vào `training.t1`–`training.t4` trong `configs/pipeline.v1.json` version `1.1.0-dev-uncalibrated`; bỏ file config training riêng. `load_options(task)` chỉ đọc/validate model, seed và đường dẫn của task đó. Model chính T1/T2 bám PRD; checkpoint nền SetFit/cross-encoder là lựa chọn triển khai, T5 không có model train riêng.
- Train T3/T4 không tải hoặc yêu cầu model task khác, corpus retrieval hay benchmark. Có thể train trực tiếp từ raw đã có nhãn/provenance/split, hoặc dùng split đã chuẩn bị. Không cần chạy Prepare toàn pipeline cho một task; split thiếu một nửa bị chặn.
- Tách `t3-eval`/`t4-eval` để giữ đầy đủ metric PRD sau train; T4 baseline dùng checkpoint nền trong config. `all` chỉ train T1–T4, không import/prepare/merge/eval/final. Notebook tổng có eval tùy chọn, mặc định tắt.
- Giữ provenance, kiểm nhãn/evidence, mask T2, best checkpoint, artifact không ghi đè, audit/approval/guards và final lock. Nếu benchmark có sẵn, chặn cluster/source giao với train/dev; nếu chưa có, ghi `benchmark_checked=false` và vẫn phải kiểm dữ liệu toàn pipeline trước freeze/final. Corpus T4/nhãn T2/T3/benchmark thực tế vẫn thiếu, không tự sinh dữ liệu thay thế.
- Xác minh offline: 49 test stdlib pass, gồm entry point/preflight T4 với trainer giả chỉ có config và raw T4, không có T3/corpus; dev evaluation không đọc final holdout. Chưa xác minh model/GPU thật vì thiếu dependency ML, pytest và Ruff; không cài hoặc tải thêm. Cell HF/prepare và toàn bộ saved output giữ nguyên; `.env`, `.runtime/`, dữ liệu, artifact/report, PRD và `uv.lock` giữ nguyên hash.

## Sửa Prepare trong notebook tổng — 17/12/2026

- Thay vòng lặp bắt buộc raw T1 bằng helper `prepare_splits()` dùng chung CLI; T1 dùng HF processed local khi chưa có raw T1, vẫn loại nguồn dành cho benchmark và giữ source test ngoài train/dev.
- Helper liệt kê T2/T3/T4/benchmark còn thiếu trước khi đọc/ghi split; không tạo dữ liệu thay thế. Output cũ và cell import HF giữ nguyên.
- 42/42 test stdlib pass, gồm regression cho thiếu input, HF fallback, benchmark exclusion và source test. Notebook hợp lệ JSON/Python; hiện prepare đầy đủ vẫn bị chặn vì chưa có bốn input đã kiểm nhãn nói trên.

## Notebook tổng 00–07 — 17/12/2026

- Gộp 9 notebook thành `training/pipeline.ipynb`, gồm import HF, prepare, T1–T5, final holdout và safety theo thứ tự cũ. Bỏ các file notebook riêng sau khi kiểm tra đủ 32 cell gốc.
- Giữ nguyên source, output, execution count và metadata của cell; chỉ đổi cell ID để duy nhất, thêm tiêu đề/mục lục và metadata nguồn. Final vẫn khóa, merge adapter vẫn cần chọn tường minh; không thực thi notebook trong bước gộp.
- Registry, README, tài liệu dataset và thông báo runtime trỏ tới notebook tổng. Các mục phía dưới ghi lại các bố cục và kiểm tra ở bước trước.
- Xác minh sau gộp: 39/39 test stdlib pass; notebook tổng hợp lệ JSON/Python, cell ID duy nhất và đủ 32 cell gốc. Checker cấm output vẫn fail vì output HF/prepare được bảo toàn. `git diff --check` pass; không chạy training hoặc tải thêm dữ liệu/model.

## Training một module và notebook phẳng — 17/12/2026

- Gom toàn bộ cấu hình, provenance và hàm train về `src/email_agent/training.py`; bỏ package con. CLI và tests import cùng module, giữ nguyên các entry point.
- Chuyển cả 9 notebook trực tiếp vào `training/`: mỗi T1–T5 một notebook, cùng import/prepare/final/safety; không còn thư mục con. HF/prepare chỉ chuyển vị trí, giữ nguyên byte nội dung và saved output. Cập nhật registry, tài liệu và thông báo runtime tới đường dẫn mới.

## Refactor training — 17/12/2026

- Notebook T1–T4 và `scripts/train.py` dùng chung module `email_agent.training`; giữ entry point `train_t1`–`train_t4`, `merge_t2`, `setup`. T5/final/safety vẫn dùng evaluator hiện có, không tự mở final holdout.
- Thêm `configs/pipeline.v1.json` có validation: model/revision, hyperparameter và đường dẫn adapter/merge T2. Seed và artifact inference vẫn theo pipeline config. Freeze mới bao gồm training config; không sửa manifest/artifact hiện hữu.
- Mỗi run có checkpoint và manifest riêng, hash input/code/prompt/config/lock, phiên bản thư viện và trạng thái thành công/thất bại; không tự gửi log tới dịch vụ ngoài. Artifact có sẵn bị chặn ghi đè. Train/dev được kiểm lại provenance và leakage trước training.
- T1 chọn best checkpoint bằng dev macro-F1; T2/T4 chọn dev loss; SetFit chọn embedding loss. T2 chỉ tính loss trên completion, giữ EOS, chặn evidence sai/template lệch/mẫu vượt max length; QLoRA dùng NF4/double quant và BF16 khi GPU hỗ trợ. Base identity/revision trong PEFT được dùng cho merge.
- Đã tham khảo tài liệu chính thức Transformers, TRL, PEFT, SetFit và Sentence Transformers; nguồn và quyết định giữ stack hiện có được ghi trong `training/README.md`. Không thêm dependency hoặc đổi `uv.lock`.
- Xác minh offline: **39/39 test stdlib pass**, 9 notebook hợp lệ JSON/Python; CLI `t1`–`t4`/`all --check` báo thiếu prerequisite và không chạy training; `git diff --check` pass. Pytest/Ruff và các framework ML chính chưa cài nên chưa kiểm integration train/GPU. Checker notebook vẫn vướng saved output HF/prepare có trước, giữ nguyên. Lệnh `bun run asm refactor shape` không chạy được vì repo không có script `asm`.
- HF import/prepare, raw/processed HF, data prep helper/test, `.env`, `.runtime/`, artifact/report, PRD và lock giữ nguyên hash đầu phiên. Chưa chạy train, tải model/dataset, tạo ticket hay commit; T4 vẫn thiếu corpus thay thế.

## Cập nhật 17/12/2026 — chỉ giữ nguồn HF

- Đã bỏ dữ liệu demo, file example và notebook/metadata nguồn Public Jira từ Zenodo. Nguồn tải dataset duy nhất hiện cấu hình là HF Email Intent; raw/processed HF được giữ nguyên.
- Giữ module T1–T5, guard, approval, idempotency, audit và test invariant. Dữ liệu kiểm thử được tạo trong Python dưới `tests/`, không được dùng làm training/benchmark.
- CLI seed yêu cầu `--path`; image Docker không kèm corpus. Safety notebook yêu cầu bộ nhãn chính thức và corpus ở `JIRA_PATH` trong model mode.
- Chưa có nguồn corpus/cặp duplicate HF thay thế được xác minh. Nhãn T2/T3 và benchmark đầy đủ vẫn cần chuẩn bị; không coi Email Intent là dữ liệu issue/duplicate.
- 29/29 test `*_stdlib.py` pass sau khi bỏ phụ thuộc file demo. Phần dưới là kết quả lịch sử ngày 16/12/2026, không mô tả dataset/asset hiện còn trong workspace.
- Xác minh lại trong phiên này: 29/29 test stdlib pass; JSON/cú pháp Python của cả 9 notebook và source/test/script hợp lệ. Checker notebook vẫn fail vì saved output có trước ở notebook import HF (prepare cũng có saved output); giữ nguyên các output này.
- Pytest và Ruff chưa cài trong `.venv` hoặc PATH, nên chưa chạy full pytest/API và lint; không cài thêm dependency. CLI help xác nhận `--path` bắt buộc, thiếu đường dẫn bị từ chối trước khi khởi tạo service; `MockJira.seed` vẫn chặn ghi đè kho hiện hữu.
- Không còn tham chiếu đến đường dẫn đã xóa trong source/config/docs/notebook/build/test. Registry JSON và parent hợp lệ; `git diff --check` pass. Notebook HF, prepare, raw/processed Email Intent, helper/test data prep, `uv.lock`, `.env`, `.runtime/`, artifact/report và PRD được giữ nguyên so với đầu phiên này.

## Ghi nhận lịch sử — 16/12/2026

## Đã có

- Kiến trúc nền trước triển khai; schema shared state; pipeline T1–T5 và bounded tool agent.
- Một cổng LLM gọi Ollama native với JSON schema, thinking và model alias cho extraction adapter.
- Code runtime cho DistilBERT/LR, Qwen extraction, SetFit, BM25/BGE/RRF/cross-encoder; demo backend chọn tường minh.
- PostgreSQL qua SQLAlchemy, SQLite cho demo; event snapshot có revision, JSONL audit export; mock Jira atomic JSON/file lock/idempotency/read-back.
- CLI human review có hiển thị toàn state, edits và xác nhận; API bearer token; guard kiểm lại trước tạo ticket.
- Cấu hình local có token/password riêng; Compose và Dockerfile.
- Khi kiểm tra ban đầu có 10 notebook; sau khi bỏ notebook nguồn Jira, còn **9 notebook**: import HF, prepare, T1–T4, T5 dev, final test và safety.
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
- Chưa có 150 synthetic đã duyệt, benchmark 200 email, annotation độc lập và corpus issue. Nguồn Public Jira v7 có trong `configs/datasets.v1.json`, chưa tải dump. Fixture kiểm thử không thay benchmark.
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

`docs/DATASETS.md` và registry chỉ dùng Public Jira Dataset v7 cho T1–T5 và benchmark. T2/T3/T4/benchmark/safety chính thức vẫn cần xây/gán nhãn, không được coi fixture kiểm thử là dataset đã nghiệm thu.
