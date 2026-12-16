# Training theo pipeline

Nguồn dữ liệu cho từng task, DOI/revision, mapping và cách nhập: [docs/DATASETS.md](../docs/DATASETS.md). Registry: [configs/datasets.v1.json](../configs/datasets.v1.json).

Chạy notebook từ repo bằng Python 3.12: `uv sync --extra dev --extra ml --extra training`, sau đó `uv run jupyter lab`. GPU training T2 cần Linux CUDA; cài thêm `uv sync --extra dev --extra ml --extra training --extra gpu`. T1/T3/T4 có thể train CPU nhưng chậm. Notebook chưa chứa output/metric giả.

| Nhóm | Notebook | Input | Artifact |
|---|---|---|---|
| Nguồn T1 | 00_data/01_import_email_intent.ipynb | Hugging Face Email Intent | raw + provenance manifest |
| Nguồn Jira | 00_data/02_public_jira_sources.ipynb | Zenodo Public Jira v7 | metadata + artifact checksum |
| Data | 00_data/prepare.ipynb | raw/{t1,t2,t3,t4,benchmark}.jsonl | splits + manifest |
| TV2 — T1 | 01_t1_intent/train.ipynb | text, label | TF-IDF/LR + DistilBERT |
| TV3 — T2 | 02_t2_extraction/train.ipynb | email, bug_record | Qwen LoRA + merge/export recipe |
| TV1 — T3 | 03_t3_completeness/train.ipynb | field_name, value, label | SetFit |
| TV4 — T4 | 04_t4_duplicates/train.ipynb | query, passage, label; benchmark + Jira | cross-encoder |
| TV5 — T5 | 05_t5_agent_eval/evaluate.ipynb | benchmark dev + artifacts | router ablation, 3 seeds |
| Cả nhóm | 05_t5_agent_eval/final_test.ipynb | benchmark test 140 | single locked final run |

Mỗi raw row có `id`, `cluster_id`, `source_ids` (list ID nguồn), `split` (`train`, `dev`, `test`). T1–T4 chỉ có train/dev; test dùng benchmark chung. Các ID cluster phải dùng chung namespace xuyên các task, bao gồm cụm duplicate. Benchmark chỉ dev/test và mỗi row thêm:

```json
{"id":"B-001","cluster_id":"jira-cluster-01","source_ids":["jira:ABC-12"],"split":"dev","email":{"email_id":"B-001","subject":"...","body":"...","sender":"person@example.test","date":"2026-01-02T00:00:00Z","attachments":[],"source_issue_key":"ABC-12","retrieval_cutoff":"2026-01-01T00:00:00Z"},"decision":"CLARIFY","intent":"BUG_REPORT","bug_record":{},"missing_fields":[],"ambiguous_fields":[],"duplicate_keys":[]}
```

`bug_record` phải là schema runtime đầy đủ. `retrieval_cutoff` là thời điểm source issue được tạo, không phải thời điểm email synthetic. `duplicate_keys` chỉ gồm các issue còn có trong corpus sau cutoff. Nguồn T1 đã có trong `configs/datasets.v1.json`: [Email Intent Dataset](https://huggingface.co/datasets/jibinsajujoseph/email-intent-dataset). Notebook `00_data/01_import_email_intent.ipynb` giữ revision nguồn và xuất supervised/needs_review riêng. Trước `prepare.ipynb`, cần gán cluster gần trùng, loại ID đã dành cho benchmark và chuyển dữ liệu import sang hợp đồng `data/raw/t1.jsonl` (id, cluster_id, source_ids, split, text, label). Không đổi test nguồn thành dev để tuning. Nguồn Jira đã chốt phiên bản Public Jira v7 (`10.5281/zenodo.15719919`); chọn một repository cụ thể sau khi inspect dump. Notebook `00_data/02_public_jira_sources.ipynb` lấy metadata và checksum, mặc định không tải archive. Nhập dữ liệu công khai sau khi xác minh license; không trộn email thật.

- T1: label chỉ BUG_REPORT/NOT_BUG_REPORT; performance/login có thể đặt `threshold_only: true` ở dev để đánh giá uncertainty, không dùng train.
- T2: `email` theo schema, `bug_record` đúng schema và quote; mỗi email synthetic cần người duyệt nhãn trước train.
- T3: field_name, value, label (`CLEAR`/`AMBIGUOUS`), các trường thiếu được bắt bằng rules.
- T4: query, passage, label 0/1; source_ids chứa ID cả hai issue, cùng cụm duplicate cùng split.
- Data notebook kiểm leakage xuyên task, hash dữ liệu và yêu cầu đúng 60 dev/140 test. Không dùng 4 email demo để báo metric.

Tuning threshold chỉ trên dev; sửa bản sao config version mới rồi khóa, ghi model digest/prompt hash và lock dependency. Notebook test không tự mở khóa, cần đổi `ALLOW_FINAL_TEST=True` khi mọi artifact đã khóa. Chạy một lần, bao gồm 3 seed cho T5 trong cùng lần. Nếu lỗi giữa chừng, giữ marker và kết quả dở dang; điều tra trước khi mở một nghiên cứu mới.

LoRA Qwen3.5 dùng kiến trúc đa phương thức với dữ liệu text; chỉ target projection của ngôn ngữ, không đọc attachment. Notebook cần Transformers hỗ trợ `qwen3_5`; preflight sẽ báo nếu version chưa hỗ trợ. Không gọi API LLM cloud.

Trước final holdout: resolve và lưu `uv.lock`, khóa config đã hiệu chỉnh, chạy `uv run python scripts/freeze_artifacts.py`. Final notebook kiểm hash từng artifact/prompt/config/lock và digest model Ollama trước khi tạo marker. Safety notebook nằm ở `06_safety/`; bộ 20 fixture chỉ là smoke test.
