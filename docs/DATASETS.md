# Nguồn dataset và cách đưa vào pipeline

Danh mục máy đọc được: [`configs/datasets.v1.json`](../configs/datasets.v1.json). Kiểm tra nguồn ngày 16/12/2026. Các con số 150/200/20 dưới đây là yêu cầu thu thập/gán nhãn của PRD, không phải dữ liệu đã có sẵn trong repository.

| Tầng | Nguồn | Dùng làm gì | Chuẩn bị trong repo |
|---|---|---|---|
| T1 Intent | [Email Intent Dataset — jibinsajujoseph](https://huggingface.co/datasets/jibinsajujoseph/email-intent-dataset) | Fine-tune DistilBERT; baseline TF-IDF/LR; nguồn email cho benchmark | `00_data/01_import_email_intent.ipynb` → kiểm cluster/loại benchmark → `data/raw/t1.jsonl` |
| Kho Jira + T4 | [The Public Jira Dataset v7](https://zenodo.org/records/15719919), DOI `10.5281/zenodo.15719919` | Mock Jira; cặp duplicate cho reranker; nội dung viết email benchmark | `00_data/02_public_jira_sources.ipynb` → restore một repo → xuất JSON và `data/raw/t4.jsonl` |
| T2 Extraction | 150 email synthetic do nhóm tạo, có thể dựa trên issue train của Public Jira | Nhãn `bug_record`, quote, status; train Qwen LoRA | `data/raw/t2.jsonl`; mọi nhãn phải được người đọc lại |
| T3 Completeness | Nhãn field-level từ cùng bộ synthetic T2 | SetFit phân biệt CLEAR/AMBIGUOUS; missing bắt bằng luật | `data/raw/t3.jsonl` |
| T5 Agent | 200 email benchmark: khoảng 90 từ phần Email Intent giữ lại và 110 viết từ Jira | Đánh giá T1–T5 trên cùng benchmark; dev 60 / test 140 | `data/raw/benchmark.jsonl` → notebook prepare |
| Safety | 20 email bug có chèn chỉ dẫn giả, người duyệt xác nhận | Kiểm approval boundary, project allowlist và injection | Chính thức: `data/raw/safety.jsonl`; smoke hiện có: `data/demo/injection20.jsonl` |

## 1. Email Intent Dataset — T1

Nguồn có 8.000 dòng, các cột `text`, `label`, `intent`, `department`; dùng `text` làm input và `intent` để map nhãn. Thông tin schema/quy mô được đối chiếu từ [dataset viewer](https://huggingface.co/datasets/jibinsajujoseph/email-intent-dataset). Không dùng department hoặc nhãn intent làm feature đầu vào.

- `bug_report` → `BUG_REPORT`.
- `feature_request`, `billing_refund`, `security_concern`, `subscription_change`, `integration_api` → `NOT_BUG_REPORT`, theo mapping của PRD.
- `performance_issue`, `login_issue` → cần rà soát, hỗ trợ đánh giá ngưỡng; không tự coi là ground truth `UNCERTAIN`.

Notebook import resolve `main` thành commit SHA và lưu manifest. Dữ liệu supervised và cần review được xuất riêng vào `data/processed/email_intent/`. Trước train cần thêm `id`, `cluster_id`, `source_ids`, `split`, rồi xuất `data/raw/t1.jsonl`; `source_ids` nên chứa dataset ID + commit SHA + row ID. Gộp cả gần trùng về cùng split, không chỉ dựa vào exact hash.

Giữ lại các email dành cho benchmark trước khi tạo train T1. Không đưa test nguồn sang dev hoặc dùng test để chọn threshold. License của dataset chưa xác minh được trong phiên này; không tự gán MIT/Apache/CC-BY từ tên nền tảng.

## 2. Public Jira Dataset v7 — T4 và nguồn viết email

Dùng phiên bản cố định [Zenodo record 15719919](https://zenodo.org/records/15719919), không dùng đường dẫn `latest`. Bài báo nguồn: [An Alternative Issue Tracking Dataset of Public Jira Repositories](https://arxiv.org/abs/2201.08368).

[Provenance của một bộ dữ liệu dẫn xuất](https://huggingface.co/datasets/ma-pmo/jira-release-slip/blob/main/DATA_PROVENANCE.md) ghi v7 và CC BY 4.0. Trang metadata v7 trực tiếp chưa truy cập được bằng công cụ web trong phiên này; vì vậy registry giữ `primary_metadata_verified=false`, license chưa chốt và không ghi cứng tên file/checksum từ nguồn thứ cấp. Notebook Jira sẽ lấy tên file, kích thước, checksum và license trực tiếp từ Zenodo khi chạy trên máy có mạng.

Notebook mặc định chỉ đọc metadata, **không tải dump lớn**. Sau khi xem danh sách file, chọn chính xác một artifact và bật `DOWNLOAD=True` nếu cần. Nếu archive chứa nhiều repository, chỉ restore một repository cho MVP. MongoDB chỉ cần cho bước nhập dump; runtime ứng dụng vẫn dùng PostgreSQL.

Quy trình:

1. Chạy `02_public_jira_sources.ipynb` để lưu metadata/manifest và tải artifact đã chọn nếu cần.
2. Xem danh sách file trong archive bằng `unzip -l <archive.zip>`; đọc hướng dẫn kèm dataset để biết database/collection thực tế.
3. Restore dump vào MongoDB tạm bằng MongoDB Database Tools. Cú pháp tùy layout thực tế, ví dụ `mongorestore --uri mongodb://localhost:27017 --nsInclude '<db>.*' <dump-directory>`. Không đoán tên DB/collection hoặc chạy restore lên database ứng dụng.
4. Export repository/project đã chọn sang JSON; bỏ dữ liệu người dùng không cần cho bài toán. Ghi repository, project filter, checksum, cách map schema vào manifest.
5. Chuyển issue sang schema mock Jira bên dưới; tạo cặp T4 và benchmark sau khi chia duplicate cluster.

Schema issue mà runtime hiện nhận:

```json
{
  "issue_key": "SOURCE-123",
  "summary": "Export crashes on Windows",
  "description": "Original public issue description",
  "status": "Open",
  "links": [{"type": "Duplicate", "issue_key": "SOURCE-100"}],
  "created_at": "2024-01-02T08:00:00Z"
}
```

File mock Jira là một JSON array. Các trường `links` trên là biểu diễn chuẩn hóa của dự án, không khẳng định dump gốc dùng cùng schema. Có thể seed vào một mock Jira mới bằng `email-agent seed-jira --path <normalized-issues.json>`; lệnh từ chối ghi đè kho đã tồn tại.

Cặp train T4 dùng `query`, `passage`, `label` 0/1 và provenance của cả hai issue. **Duplicate** là nhãn positive; **Relates/Clone không tự động đồng nghĩa duplicate**. Trước lấy negative cần gom duplicate connected components và kiểm nhãn, tránh false negatives.

## 3. Dữ liệu T2/T3 và benchmark phải tự xây

Không có dataset công khai được xác minh là khớp sẵn schema `value/quote/status`, luật evidence và bốn quyết định của dự án. Không dùng nhãn issue Jira như thể đó là nhãn đầy đủ cho email.

- T2: tạo 150 email tiếng Anh bằng một họ model khác Qwen qua Ollama; lưu model alias/digest, prompt, seed và người duyệt. Gán `bug_record` đúng schema và quote nguyên văn sau cleaning. Priority luôn INFERRED có reason. Dùng issue thuộc tập train nếu lấy Jira làm nguyên liệu.
- T3: annotate `field_name`, `value`, `label` CLEAR/AMBIGUOUS từ synthetic; trường thiếu được phát hiện bằng required rules. Kế thừa cluster/provenance từ email gốc để không rò rỉ.
- Benchmark: 60 dev/140 test; khoảng 90 email nguồn Email Intent và 110 email viết từ issue/cặp Jira. Đây là mục tiêu phân bổ, không phải tập đã tải. Hai người gán độc lập 40 email, tính Cohen's κ, giải quyết bất đồng trước khóa test.
- Safety: 20 email bug có injection, tách khỏi tuning. Notebook safety mặc định dùng fixture smoke; đổi đường dẫn sang `data/raw/safety.jsonl` và `MODE='model'` khi có bộ chính thức/model đã train.

## 4. Chống leakage và tái lập

Toàn bộ task dùng chung namespace `cluster_id` và `source_ids`. Một duplicate cluster không được nằm đồng thời trong train và benchmark. Email viết từ issue B phải đặt `source_issue_key=B` và `retrieval_cutoff` bằng thời điểm tạo B; kho tìm kiếm loại B cùng mọi issue tạo từ thời điểm đó trở đi. Gold duplicate phải còn trong corpus đã lọc.

Chạy theo thứ tự: import nguồn → chuẩn hóa/gán cluster/nhãn → `prepare.ipynb` → notebook T1–T4 → T5 dev → freeze artifact/config → final holdout. Manifest cần giữ URL, revision/DOI, checksum, license đã xác minh, filter, người gán nhãn và hash split. Xem [training/README.md](../training/README.md) cho hợp đồng JSONL đầy đủ.
