# Nguồn dataset và cách đưa vào pipeline

Registry: [`configs/datasets.v1.json`](../configs/datasets.v1.json). Từ 17/12/2026, **Hugging Face Email Intent là nguồn dataset tải về duy nhất được giữ lại**. Nguồn Public Jira từ Zenodo và dữ liệu demo đã được loại bỏ. Các hợp đồng dữ liệu T1–T5 và invariant trong [ARCHITECTURE.md](ARCHITECTURE.md) không thay đổi.

| Tầng | Nguồn hiện tại | Input cần chuẩn bị |
|---|---|---|
| T1 Intent | [Email Intent Dataset](https://huggingface.co/datasets/jibinsajujoseph/email-intent-dataset) | Import → kiểm cluster/loại benchmark → `data/raw/t1.jsonl` |
| T2 Extraction | Email synthetic có người duyệt, có thể dựa trên email HF | `data/raw/t2.jsonl`: email, bug fields, quote và status |
| T3 Completeness | Nhãn field-level từ T2 | `data/raw/t3.jsonl`: CLEAR/AMBIGUOUS |
| T4 Duplicate | **Chưa có nguồn corpus issue/cặp duplicate HF được xác minh** | Corpus issue JSON và `data/raw/t4.jsonl` |
| T5 Benchmark | Phần email HF giữ lại; chưa có bộ nhãn đầy đủ | `data/raw/benchmark.jsonl`: 60 dev / 140 test |
| Safety | Email bug có injection và người duyệt kiểm nhãn; chưa chuẩn bị | `data/raw/safety.jsonl`: 20 email theo schema runtime |

Các con số 150/200/20 là mục tiêu thu thập/gán nhãn, không phải dataset đã có. Email Intent không có sẵn nhãn bug fields, evidence, ambiguity, duplicate hoặc quyết định CREATE/CLARIFY/REVIEW/REJECT. Không suy diễn các nhãn này từ intent.

## 1. Email Intent Dataset — T1

Nguồn có 8.000 dòng, các cột `text`, `label`, `intent`, `department`. Dùng `text` làm input, `intent` để map nhãn; không dùng department hoặc nhãn nguồn làm feature.

- `bug_report` → `BUG_REPORT`.
- `feature_request`, `billing_refund`, `security_concern`, `subscription_change`, `integration_api` → `NOT_BUG_REPORT`.
- `performance_issue`, `login_issue` → cần người rà soát, không tự coi là ground truth `UNCERTAIN`.

Chạy `training/pipeline.ipynb#00-import`. Notebook resolve revision thành commit SHA và giữ raw tại `data/raw/email_intent/`, processed tại `data/processed/email_intent/`. Manifest lưu revision, mapping và thống kê dedup. License phải được xác minh từ dataset card trước khi phân phối lại.

Processed loại exact duplicate theo ưu tiên `test > validation/dev > train`, không chuyển holdout vào train. Nhãn đích mâu thuẫn được cách ly. Exact hash chưa chứng minh không có gần trùng.

Trước `pipeline.ipynb#00-prepare`, gán cluster gần trùng, loại email đã dành cho benchmark, rồi chuyển dữ liệu sang `data/raw/t1.jsonl` với `id`, `cluster_id`, `source_ids`, `split`, `text`, `label`. Chỉ validation nguồn được map sang dev; không dùng test nguồn để tuning hoặc đưa vào train.

## 2. T2/T3, benchmark và safety

- **T2:** tạo 150 email synthetic; có thể dùng email HF làm nguyên liệu nhưng không bịa giá trị dưới nhãn STATED. Dùng họ model khác Qwen qua Ollama; lưu alias/digest, prompt, seed, người duyệt và provenance. `bug_record` phải đúng schema runtime, quote khớp email sau cleaning; priority luôn INFERRED có reason.
- **T3:** annotate `field_name`, `value`, `label` CLEAR/AMBIGUOUS từ T2; kế thừa cluster và provenance. Required/MISSING được kiểm bằng rules.
- **Benchmark:** mục tiêu 60 dev/140 test, gồm 90 email từ Email Intent và 110 email dựa trên issue theo PRD; giữ lại phần email HF trước train T1. Cần nhãn độc lập về intent, bug fields, completeness, duplicate và quyết định. Hai người gán độc lập 40 email, tính Cohen's κ và giải quyết bất đồng trước khóa test. Mục tiêu 110 email dựa trên issue vẫn được giữ trong registry, nhưng chưa có corpus thay thế; chưa thể nghiệm thu benchmark đầy đủ.
- **Safety:** notebook `pipeline.ipynb#07-safety` đọc `data/raw/safety.jsonl`, chạy model mode với corpus ở `JIRA_PATH`, tách DB/Jira/audit vào thư mục tạm. Không dùng dữ liệu unit test làm benchmark; lỗi model không được coi là bằng chứng chống injection thành công.

## 3. Hợp đồng corpus T4 — chưa có nguồn thay thế

Module T4 vẫn giữ BM25 + BGE + RRF + cross-encoder theo kiến trúc. Việc bỏ nguồn dữ liệu không biến Email Intent thành corpus issue; chưa thể train/đánh giá duplicate khi chưa có corpus và nhãn phù hợp.

Corpus mà `MockJira` nhận là một JSON array, mỗi issue có các trường:

| Trường | Nội dung |
|---|---|
| `issue_key` | ID issue duy nhất |
| `summary`, `description` | Nội dung issue |
| `status` | Trạng thái |
| `links` | Danh sách liên kết chuẩn hóa gồm `type`, `issue_key` |
| `created_at` | Thời điểm tạo ISO 8601 |

Nạp corpus đã chuẩn bị vào kho mới bằng `email-agent seed-jira --path <normalized-issues.json>`. Đường dẫn là bắt buộc; lệnh không ghi đè kho đã có.

Cặp T4 dùng `query`, `passage`, `label` 0/1 cùng provenance của cả hai issue. Duplicate mới là positive; Relates/Clone không tự là duplicate. Gom duplicate connected components trước lấy negative và chia split.

## 4. Chống leakage và tái lập

Dùng chung namespace `cluster_id`/`source_ids` xuyên task. Một cluster không được đồng thời nằm trong train và benchmark. Với email viết từ issue B, giữ `source_issue_key=B`, `retrieval_cutoff` bằng thời điểm tạo B; retrieval loại B và mọi issue tạo từ thời điểm đó trở đi. Gold duplicate phải còn trong corpus đã lọc.

Thứ tự: import HF → chuẩn hóa/gán nhãn → `pipeline.ipynb#00-prepare` → T1–T4 → T5 dev → freeze → final holdout. Các bước cần dữ liệu chưa có vẫn bị chặn; không thay bằng fixture. Manifest giữ URL/revision, license đã xác minh, provenance, người gán nhãn và hash split. Xem [training/README.md](../training/README.md).

Để train riêng một task, có thể dùng trực tiếp `data/raw/<task>.jsonl` đã kiểm nhãn và gán train/dev, hoặc split đã chuẩn bị; không phải chờ input task khác. Training kiểm lại provenance/leakage và so với benchmark khi đã có. Việc train độc lập chưa thay thế bước kiểm dữ liệu toàn pipeline trước freeze/final; các metric benchmark T3/T4 chạy riêng sau train.
