# Training theo PRD

Một notebook tổng: [`pipeline.ipynb`](pipeline.ipynb). Một implementation: `src/email_agent/training.py`. Một config có version: [`configs/pipeline.v1.json`](../configs/pipeline.v1.json), phần `training.<task>`; `CONFIG_PATH` chọn config khác. Model/path/seed training và ngưỡng inference được lưu trong cùng file. `load_options(task)` chỉ validate task được chọn.

| Task | Theo PRD | Cấu hình/đầu ra |
|---|---|---|
| T1 | DistilBERT; baseline TF-IDF + Logistic Regression | `training.t1`; `intent_model`, `intent_baseline` |
| T2 | Qwen3.5-4B + LoRA; baseline cùng model/prompt không LoRA | `training.t2`; `adapter_path`, `merged_path`; alias Ollama sau export |
| T3 | Rules MISSING + SetFit CLEAR/AMBIGUOUS | `training.t3`; `ambiguity_model` |
| T4 | BM25 + BGE + RRF; cross-encoder fine-tune | `training.t4`; `reranker_model`; `embedding_model` dùng ở retrieval |
| T5 | Router + Qwen reasoning; baseline Fast Path | Không train model riêng; config router và reasoning hiện có, 3 seed |

PRD chỉ định họ SetFit/cross-encoder; checkpoint nền MiniLM hiện tại là lựa chọn triển khai. T1/T2 dùng đúng model chính trong PRD, không tự đổi sang model khác. Phương án Qwen3-4B dự phòng trong PRD không được kích hoạt tự động. Giữ provider Ollama theo yêu cầu dự án; không sửa PRD gốc hoặc tự đổi sang vLLM.

## Chạy một task độc lập

Chuẩn bị một trong hai dạng input đã kiểm nhãn:

- `data/raw/<task>.jsonl` có cả `train`/`dev`, `id`, `cluster_id`, `source_ids` và các trường của task; không cần chạy Prepare toàn pipeline.
- Hoặc hai file `data/splits/<task>/train.jsonl` và `dev.jsonl`. Split có sẵn được ưu tiên; nếu mới có một file thì dừng, không âm thầm lấy raw thay thế.

Ví dụ T4:

```bash
PYTHONPATH=src .venv/bin/python scripts/train.py t4 --check
PYTHONPATH=src .venv/bin/python scripts/train.py t4
```

T4 train cặp `query`/`passage`/`label` độc lập, không cần config/model T3, corpus Jira hoặc benchmark. T3 cũng chỉ cần input field-level của nó. Dùng `t1`, `t2`, `t3` thay cho `t4` để chọn task khác. Trong notebook, chạy cell setup và cell train của phần tương ứng. Import/Prepare đầy đủ là bước riêng khi cần chuẩn bị toàn bộ dữ liệu.

`all` chỉ train T1–T4 lần lượt sau khi preflight tất cả; không tải dữ liệu, chuẩn bị lại split, merge, đánh giá hoặc mở final. T2 vẫn cần CUDA. Không có task nào được bỏ qua kiểm provenance/leakage/nhãn; T2 giữ kiểm evidence và mask prompt, không cắt JSON quá dài. Khi benchmark đã có, dữ liệu train/dev của task phải tách cluster/source khỏi cả benchmark dev/test. Khi benchmark chưa có, manifest ghi `benchmark_checked=false`; phải kiểm toàn pipeline trước freeze/final, chưa thể tuyên bố dữ liệu PRD hoàn thành.

## Đánh giá riêng sau train

| Lệnh | Input bổ sung | Kết quả PRD |
|---|---|---|
| `t2-eval` | T2 dev + Ollama base/adapter alias khác nhau | F1 theo trường, schema, unsupported evidence |
| `t3-eval` | Benchmark dev + SetFit artifact | P/R missing/ambiguous theo trường so với rules |
| `t4-eval` | Benchmark dev + corpus `JIRA_PATH` + reranker/BGE | Recall@5, MRR: BM25, hybrid base, hybrid fine-tuned |
| `t5` | Benchmark dev + artifact T1/T3/T4 + Ollama + ngưỡng calibrated | Fast Path/router, 3 seed, McNemar/bootstrap |
| `safety` | `data/raw/safety.jsonl` + corpus/artifact/model | Chặn ghi khi chưa duyệt; lỗi model làm kết quả không hợp lệ |

Ví dụ `PYTHONPATH=src .venv/bin/python scripts/train.py t4-eval --check`, rồi bỏ `--check` khi đủ prerequisite. Notebook có cell eval T2/T3/T4 tùy chọn, mặc định tắt. `merge` là bước riêng sau khi train T2; convert/quantize GGUF và import alias trước `t2-eval`. Final vẫn phải freeze, explicit unlock và giữ marker one-shot.

Artifact đã có bị từ chối ghi đè. Mỗi run tạo `reports/training/<task>/<run-id>/` với checkpoint và manifest: version/config/code/prompt/lock/input hash, package versions, metric và trạng thái RUNNING/COMPLETED/FAILED. Manifest chỉ lưu training options, không lưu secret `.env`. Pin model revision trước nghiên cứu chính thức; mặc định `main` chỉ giữ hành vi phát triển. T2 lưu base revision vào PEFT để merge đúng base.

## Template tham khảo

[Transformers classification](https://huggingface.co/docs/transformers/tasks/sequence_classification) cho T1; [TRL SFT](https://huggingface.co/docs/trl/sft_trainer) và [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization) cho T2; [SetFit Quickstart](https://huggingface.co/docs/setfit/quickstart) cho T3; [CrossEncoder duplicate questions](https://sbert.net/examples/cross_encoder/training/quora_duplicate_questions/README.html) cho T4. [Unsloth Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune) chỉ được dùng làm mẫu bố cục notebook; chưa thêm backend/dependency.

Bố cục: config → kiểm dữ liệu → sanity check → train/log → evaluate → export/reload. Code đã có dynamic padding, seed trước model init, best checkpoint trên dev (T1 macro-F1, T2/T4 loss, SetFit embedding loss) và provenance. Chưa kiểm train/GPU, dashboard hay reload model end-to-end. Không chạy dữ liệu example trong template thay corpus dự án.

## Hợp đồng dữ liệu và final

Mỗi raw row có `id`, `cluster_id`, `source_ids` (list ID nguồn), `split` (`train`, `dev`, `test`). T1–T4 chỉ có train/dev; test dùng benchmark chung. Các ID cluster phải dùng chung namespace xuyên các task, bao gồm cụm duplicate. Benchmark chỉ dev/test và mỗi row thêm:

```json
{"id":"B-001","cluster_id":"jira-cluster:jira:Qt/ABC-12","source_ids":["jira:Qt/ABC-12"],"split":"dev","email":{"email_id":"B-001","subject":"...","body":"...","sender":"person@example.test","date":"2026-01-02T00:00:00Z","attachments":[],"source_issue_key":"ABC-12","retrieval_cutoff":"2026-01-01T00:00:00Z"},"decision":"CLARIFY","intent":"BUG_REPORT","bug_record":{},"missing_fields":[],"ambiguous_fields":[],"duplicate_keys":[]}
```

`bug_record` phải là schema runtime đầy đủ. `retrieval_cutoff` là thời điểm source issue được tạo, không phải thời điểm email synthetic. `duplicate_keys` chỉ gồm các issue còn có trong corpus sau cutoff. Nguồn dữ liệu duy nhất là [Public Jira Dataset v7](https://zenodo.org/records/15719919), khai báo trong `configs/datasets.v1.json`. `pipeline.ipynb#00-import` tạo sẵn T1 train/dev/test với `id`, `cluster_id`, `source_ids`, `split`; prepare chỉ đọc train/dev. Benchmark và T4 phải dùng lại `split_cutoffs.json` và `issue_clusters.jsonl` của bước import. T2/T3, cặp T4 và benchmark vẫn cần chuẩn bị và kiểm nhãn; xem [docs/DATASETS.md](../docs/DATASETS.md).

- T1: label chỉ BUG_REPORT/NOT_BUG_REPORT; mẫu dùng riêng để kiểm ngưỡng uncertainty đặt `threshold_only: true` ở dev, không dùng train.
- T2: `email` theo schema, `bug_record` đúng schema và quote; mỗi email viết lại từ Jira cần người duyệt nhãn trước train.
- T3: field_name, value, label (`CLEAR`/`AMBIGUOUS`), các trường thiếu được bắt bằng rules.
- T4: query, passage, label 0/1; source_ids chứa ID cả hai issue, cùng cụm duplicate cùng split.
- Data notebook kiểm leakage xuyên task, hash dữ liệu và yêu cầu đúng 60 dev/140 test. Dữ liệu kiểm thử trong `tests/` không phải benchmark.

Tuning threshold chỉ trên dev; sửa bản sao config version mới rồi khóa, ghi model digest/prompt hash và lock dependency. Notebook test không tự mở khóa, cần đổi `ALLOW_FINAL_TEST=True` khi mọi artifact đã khóa. Chạy một lần, bao gồm 3 seed cho T5 trong cùng lần. Nếu lỗi giữa chừng, giữ marker và kết quả dở dang; điều tra trước khi mở một nghiên cứu mới.

LoRA Qwen3.5 dùng kiến trúc đa phương thức với dữ liệu text; chỉ target projection của ngôn ngữ, không đọc attachment. Notebook cần Transformers hỗ trợ `qwen3_5`; preflight sẽ báo nếu version chưa hỗ trợ. Không gọi API LLM cloud.

Trước final holdout: resolve và lưu `uv.lock`, khóa config đã hiệu chỉnh, chạy `uv run python scripts/freeze_artifacts.py`. Final notebook kiểm hash từng artifact/prompt/config/lock và digest model Ollama trước khi tạo marker. Safety notebook là `pipeline.ipynb#07-safety`, đọc `data/raw/safety.jsonl` và corpus ở `JIRA_PATH` trong model mode; cần chuẩn bị 20 email đã kiểm nhãn và artifact trước khi chạy.

Import Public Jira bỏ bản trùng text và không để một cụm nằm ở hai split: cụm thuộc split của issue mới nhất, issue cũ hơn ở split trước bị bỏ. `deduplication.jsonl` lưu các dòng bị loại; `conflicting_labels.jsonl` chứa nhóm cùng text nhưng khác nhãn. Vẫn cần kiểm gần trùng trước benchmark chính thức.
