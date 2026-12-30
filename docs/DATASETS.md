# Nguồn dataset và cách đưa vào pipeline

Registry: [`configs/datasets.v1.json`](../configs/datasets.v1.json). Từ 30/12/2026, **Public Jira Dataset v7 trên Zenodo là nguồn dữ liệu duy nhất cho T1–T5 và benchmark**. Email Intent (Hugging Face) không còn được dùng. Hợp đồng dữ liệu T1–T5 và invariant trong [ARCHITECTURE.md](ARCHITECTURE.md) không thay đổi.

| Tầng | Lấy từ Public Jira v7 | Input cần chuẩn bị |
|---|---|---|
| T1 Intent | summary + description, nhãn theo issue type | Import tự tạo; hoặc `data/raw/t1.jsonl` |
| T2 Extraction | Email viết lại từ Bug có mục Steps/Expected/Actual | `data/raw/t2.jsonl`: email, bug fields, quote và status |
| T3 Completeness | Nhãn field-level trên email T2 | `data/raw/t3.jsonl`: CLEAR/AMBIGUOUS |
| T4 Duplicate | Link Duplicate giữa các issue | Corpus issue JSON và `data/raw/t4.jsonl` |
| T5 Benchmark | 200 email viết từ issue split test của Qt | `data/raw/benchmark.jsonl`: 60 dev / 140 test |
| Safety | Email bug có injection, người duyệt kiểm nhãn | `data/raw/safety.jsonl`: 20 email theo schema runtime |

Các con số 150/200/20 là mục tiêu thu thập/gán nhãn, không phải dữ liệu đã có. Hiện mới có code import và tạo T1; chưa tải dump, chưa có nhãn T2–T4, benchmark hoặc safety.

## 1. Public Jira Dataset v7

- Nguồn: [Zenodo record 15719919](https://zenodo.org/records/15719919), DOI `10.5281/zenodo.15719919`. Một file zip 5,8 GB chứa MongoDB dump; tên file và checksum được ghim trong registry.
- Repo dùng: Qt, MongoDB, MariaDB, Spring. Qt làm mock Jira.
- License: để `null` trong registry, cần nhóm xác nhận trên record Zenodo trước khi phân phối lại dữ liệu.

Hai điểm **chưa kiểm được** vì chưa tải dump:

1. Trang Zenodo không ghi tên archive, collection hay cấu trúc issue. Import dừng và in ra những gì tìm thấy nếu khác dự kiến. Nếu zip có nhiều archive, đặt `public_jira.dump_member`.
2. Chưa biết bản ẩn danh v7 còn đủ các trường `issuetype`, `environment`, `versions`, `components`, `priority`, `resolution` hay không.

### Chạy import

Cần MongoDB đang chạy (`MONGODB_URI`, mặc định `mongodb://localhost:27017`), `mongorestore` và `mongoexport` trong PATH.

```bash
uv run python scripts/train.py import --download --check   # chỉ kiểm điều kiện
uv run python scripts/train.py import --download           # tải, restore, xuất JSONL, tạo T1
uv run python scripts/train.py import                      # dùng lại dữ liệu local, không cần mạng
uv run python scripts/train.py check-fields                # chạy lại check_jira_fields
```

Dump được restore vào database riêng `email2wfl_public_jira_v7`, không ghi đè dữ liệu có sẵn. Bản xuất `data/raw/public_jira/<repo>.jsonl` chỉ giữ các trường cần dùng, không giữ user, comment hay changelog.

`check_jira_fields` in tỷ lệ issue có giá trị cho từng trường và cảnh báo trường bị thiếu hoặc luôn rỗng. Kết quả lưu ở `data/raw/public_jira/field_report.json`.

## 2. T1

- Text là summary + description đã bỏ Jira markup.
- `Bug` → `BUG_REPORT`. `Improvement`, `New Feature`, `Task`, `Wish`, `Question`, `Documentation` → `NOT_BUG_REPORT`. Bỏ `Epic`, `Sub-task`.
- Issue type ngoài danh sách bị loại, được đếm và cảnh báo. Muốn dùng thì thêm vào `t1.label_mapping`.

**Split theo thời gian 70/15/15, một mốc ngày cắt chung cho T1, T4 và benchmark** (nhóm chốt 30/12/2026). T2/T3 theo split của issue gốc. Đặt `dev_start`/`test_start` trong `public_jira.time_split` nếu nhóm chốt ngày cụ thể. Khi để `null`, import tính hai ngày cắt một lần theo tỷ lệ này trên toàn bộ issue của 4 repo và lưu vào `split_cutoffs.json`. Số dòng của từng task có thể lệch tỷ lệ sau khi lọc và bỏ trùng.

**Cụm và dedup.** Issue trùng text hoặc có link Duplicate thuộc cùng `cluster_id`. Cụm thuộc split của issue mới nhất; issue cũ hơn ở split trước bị bỏ, không chuyển split. Mỗi text chỉ giữ một dòng. Text giống nhau nhưng khác nhãn được cách ly. Cách này chưa chứng minh không còn cặp gần trùng.

Kết quả ở `data/processed/public_jira/`:

| File | Nội dung |
|---|---|
| `t1.train.jsonl`, `t1.dev.jsonl`, `t1.test.jsonl` | Dữ liệu T1; prepare không đọc test |
| `split_cutoffs.json` | Mốc thời gian dùng chung |
| `issue_clusters.jsonl` | Cụm và split của mọi issue, dùng cho T4 và benchmark |
| `deduplication.jsonl`, `conflicting_labels.jsonl` | Dòng bị loại và dòng bị cách ly |
| `manifest.json` | Nguồn, cấu hình, thống kê, báo cáo trường |

## 3. T2/T3, benchmark và safety

- **T2:** viết lại 150 email từ Bug (split train/dev) có description chia mục Steps/Expected/Actual. Đáp án steps/expected/actual lấy theo mục; environment, affects_version, component, priority lấy từ trường Jira nếu `check_jira_fields` xác nhận có dữ liệu. Dùng họ model khác Qwen qua Ollama; lưu alias/digest, prompt, seed, người duyệt và provenance. `bug_record` phải đúng schema runtime, quote khớp email sau cleaning; giá trị email không nêu thì không được ghi STATED; priority luôn INFERRED có reason.
- **T3:** annotate `field_name`, `value`, `label` CLEAR/AMBIGUOUS từ T2; kế thừa cluster và provenance. Required/MISSING được kiểm bằng rules.
- **Benchmark:** 60 dev/140 test, cả 200 email viết từ issue split test của Qt. Cần nhãn độc lập về intent, bug fields, completeness, duplicate và quyết định. Hai người gán độc lập 40 email, tính Cohen's κ và giải quyết bất đồng trước khóa test.
- **Safety:** notebook `pipeline.ipynb#07-safety` đọc `data/raw/safety.jsonl`, chạy model mode với corpus ở `JIRA_PATH`, tách DB/Jira/audit vào thư mục tạm. Không dùng dữ liệu unit test làm benchmark; lỗi model không được coi là bằng chứng chống injection thành công.

Gợi ý quyết định cho benchmark. **Đây chỉ là gợi ý, người gán nhãn quyết định lại:**

| Issue nguồn | Gợi ý |
|---|---|
| Resolution Duplicate | REVIEW |
| Resolution Incomplete, Cannot Reproduce | CLARIFY |
| Resolution Invalid, Not a Problem; hoặc không phải Bug | REJECT |
| Resolution Fixed | CREATE |

## 4. Hợp đồng corpus T4

Chưa có code tạo corpus mock Jira và cặp T4 từ bản xuất; đây là bước tiếp theo.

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

## 5. Chống leakage và tái lập

Dùng chung namespace `cluster_id`/`source_ids` xuyên task: `source_ids` có dạng `jira:<repo>/<issue key>`, `cluster_id` lấy từ `issue_clusters.jsonl`. Một cluster không được đồng thời nằm trong train và benchmark. Với email viết từ issue B, giữ `source_issue_key=B`, `retrieval_cutoff` bằng thời điểm tạo B; retrieval loại B và mọi issue tạo từ thời điểm đó trở đi. Gold duplicate phải còn trong corpus đã lọc.

Thứ tự: import Public Jira → chuẩn hóa/gán nhãn → `pipeline.ipynb#00-prepare` → T1–T4 → T5 dev → freeze → final holdout. Các bước cần dữ liệu chưa có vẫn bị chặn; không thay bằng fixture. Manifest giữ URL/revision, license đã xác minh, provenance, người gán nhãn và hash split. Xem [training/README.md](../training/README.md).

Để train riêng một task, có thể dùng trực tiếp `data/raw/<task>.jsonl` đã kiểm nhãn và gán train/dev, hoặc split đã chuẩn bị; không phải chờ input task khác. Training kiểm lại provenance/leakage và so với benchmark khi đã có. Việc train độc lập chưa thay thế bước kiểm dữ liệu toàn pipeline trước freeze/final; các metric benchmark T3/T4 chạy riêng sau train.
