# SPEC — `mcp-ops-agent` (Tuần 1–3: MCP servers Track B + Core Policy Engine + Track A `tau2-bench`)

> Nguồn sự thật cho interface. Kiểu dữ liệu chuẩn nằm ở [`src/schemas.py`](src/schemas.py), hằng số ở [`src/config.py`](src/config.py). Nếu SPEC và code lệch nhau → báo Coordinator, không tự “chọn một bên”.
> Phạm vi file này: Tuần 1 (sql_server, rag_server, data), Tuần 2 (mcp_client, core, telemetry, cli), và Tuần 3 (`PolicyEngine` deferral, `tau_agent.py`, `data/fetch_tau2.py`, `eval/splits.py`, `eval/run_tau_eval.py`).

## 0. Lệnh chạy (Windows không có `make` — dùng cột phải)

| Make target | Lệnh tương đương (PowerShell, từ repo root) |
|---|---|
| `make sync` | `uv sync` (cần mạng) |
| `make db` | `uv run python -m data.build_db` (cần `kaggle.json` + mạng) |
| `make laws` | `uv run python -m data.fetch_laws` (cần mạng) |
| `make data` | hai lệnh trên |
| `make index` | `uv run python -m src.mcp_servers.rag_server --build-index` (tải model fastembed lần đầu → cần mạng) |
| `make test` | `uv run pytest` |
| `make lint` | `uv run ruff check src tests data` |
| — | chạy server: `uv run python -m src.mcp_servers.sql_server` / `uv run python -m src.mcp_servers.rag_server` |
| `make eval-a/eval-b/demo` | stub, Tuần 2+ |

`data/` là namespace package (không cần `data/__init__.py`): script dữ liệu chạy bằng `python -m data.<module>` để `import src.config` hoạt động.

---

## 1. Quy ước chung cho mọi MCP tool

- Server dùng `mcp` Python SDK **v1** (`from mcp.server.fastmcp import FastMCP`, pin `mcp<2`), transport **stdio** (`mcp.run()` / `mcp.run(transport="stdio")`). Tên server: `ops-sql`, `ops-rag`.
- Mỗi tool **trả về đúng một pydantic model** trong `src/schemas.py` (annotate kiểu trả về, ví dụ `-> SqlResult`) → FastMCP sinh `structuredContent` + `TextContent` JSON. Không trả dict tự chế.
- **No silent fallback:** lỗi dự kiến (guard chặn, SQL lỗi, thiếu DB, tham số sai) **không raise** ra MCP mà trả `status != "ok"` + `error` mô tả đủ để LLM tự sửa. Exception bất ngờ: bắt ở biên tool, log traceback ra stderr, trả `status="error"`, `error="<ExceptionType>: <msg>"`.
- `status` ∈ `ToolStatus` = `ok | blocked | error | timeout | tool_unavailable | failed`. Ở Tuần 1 server chỉ dùng `ok | blocked | error | timeout`. (`tool_unavailable` do `mcp_client` đặt, `failed` do policy engine đặt — Tuần 2.)
- **stdio sạch:** cấm `print()` trong `src/` (ruff `T20` bắt). Logging: `logging.basicConfig(stream=sys.stderr, level=config.LOG_LEVEL)` ở `main()` của server, trước mọi import nặng có thể log. Không thư viện nào được ghi stdout (kiểm tra bằng test stdio).
- Đường dẫn luôn lấy từ `src.config` (đã resolve tuyệt đối theo `PROJECT_ROOT`); không hard-code.

---

## 2. `sql_server.py` — `python -m src.mcp_servers.sql_server`

### 2.1 Tools

#### `get_schema() -> SchemaInfo`
Liệt kê bảng + view của `ops.db` (bỏ `sqlite_*`). Dùng connection **nội bộ** `mode=ro` (không qua authorizer của user SQL, vì cần `PRAGMA table_info`/`sqlite_master`), mở–đóng mỗi lần gọi.
```json
{"status": "ok",
 "tables": {"orders": [{"name": "order_id", "type": "TEXT", "notnull": true, "pk": true},
                       {"name": "customer_id", "type": "TEXT", "notnull": false, "pk": false}, "..."],
            "...": []},
 "views": {"v_order_delivery": [{"name": "order_id", "type": "", "notnull": false, "pk": false}, "..."]},
 "error": null}
```
DB không tồn tại → `{"status":"error","tables":{},"views":{},"error":"database not found: <DB_PATH>; run `uv run python -m data.build_db`"}`.

#### `get_as_of_date() -> AsOfDate`
Trả hằng `config.AS_OF_DATE` (không truy vấn DB).
```json
{"status": "ok", "as_of_date": "2018-10-17 17:30:18", "error": null}
```
Docstring tool phải nói rõ: “Mọi khái niệm ‘hôm nay / hiện tại’ trong Track B = AS_OF_DATE; không dùng `'now'`/`CURRENT_*`.”

#### `run_readonly_sql(query: str) -> SqlResult`
```json
{"status": "ok", "columns": ["order_status", "n"], "rows": [["delivered", 96478], ["shipped", 1107]],
 "row_count": 2, "truncated": false, "error": null, "guard_layer": null}
```
```json
{"status": "blocked", "columns": [], "rows": [], "row_count": 0, "truncated": false,
 "error": "blocked by realtime guard: 'now' is not allowed; use AS_OF_DATE '2018-10-17 17:30:18' (get_as_of_date)",
 "guard_layer": "realtime"}
```
```json
{"status": "timeout", "columns": [], "rows": [], "row_count": 0, "truncated": false,
 "error": "query exceeded 3.0s and was interrupted", "guard_layer": "timeout"}
```
```json
{"status": "error", "columns": [], "rows": [], "row_count": 0, "truncated": false,
 "error": "no such column: order_date", "guard_layer": null}
```
Quy tắc:
- `guard_layer` khác `null` **iff** `status ∈ {blocked, timeout}`.
- `rows`: chỉ scalar JSON (`int | float | str | null`). `bytes` (Olist không có) → chuỗi hex.
- `row_count == len(rows) ≤ SQL_MAX_ROWS (50)`.
- `truncated == true` **iff** kết quả thật có > 50 dòng (lấy `fetchmany(51)`, trả 50 dòng đầu). Đúng 50 dòng → `false`. **Không** viết lại SQL để chèn `LIMIT`.
- Query rỗng / chỉ whitespace → `blocked`, `parse`.

### 2.2 Thực thi
- Toàn bộ phần chạm `sqlite3` chạy trong `await asyncio.to_thread(...)`. **Mỗi lần gọi mở connection mới** trong thread đó (sqlite3 connection gắn thread), đóng trong `finally`.
- Mở: `sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)`. File không tồn tại → `status="error"` như `get_schema` (với `mode=ro` sqlite sẽ không tạo file mới).

### 2.3 Sáu lớp guard (thứ tự cố định, lớp đầu tiên chặn sẽ ghi vào `guard_layer`)

| # | `guard_layer` | Cơ chế | Kết quả khi vi phạm |
|---|---|---|---|
| 1 | `parse` | `sqlglot.parse(query, dialect="sqlite")`, bỏ phần tử `None`; phải còn **đúng 1** statement; gốc phải là `exp.Select` (kể cả có `WITH`/CTE, `WITH RECURSIVE`) hoặc set-operation của Select (`exp.Union/Intersect/Except`). Ngoài ra duyệt toàn cây: có node DML/DDL/command (`Insert, Update, Delete, Merge, Create, Drop, Alter, Command, Pragma, Attach, Detach, Transaction...`) → chặn. Bảng/hàm có tên bắt đầu `pragma_` (table-valued pragma) → chặn. Lỗi parse → chặn. | `blocked` |
| 2 | `realtime` | Chặn mọi biến thể “thời gian thực” (xem §2.4). | `blocked` |
| 3 | `readonly` | Connection mở `mode=ro`, `uri=True`. Mọi ghi lọt qua → `sqlite3.OperationalError: attempt to write a readonly database`. | `blocked` |
| 4 | `authorizer` | `conn.set_authorizer(cb)`: chỉ `SQLITE_OK` cho `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`, `SQLITE_RECURSIVE` (bắt buộc, nếu không mọi `WITH RECURSIVE` bị chặn); mọi action khác (`SQLITE_ATTACH`, `SQLITE_PRAGMA`, `SQLITE_INSERT`, ...) → `SQLITE_DENY`. Lỗi `not authorized` → chặn. (Đã kiểm: `SELECT * FROM pragma_table_info('x')` kích hoạt `SQLITE_PRAGMA`.) | `blocked` |
| 5 | `timeout` | `conn.set_progress_handler(cb, N)` (N≈1000 VM ops); `cb` trả khác 0 khi `time.monotonic() - t0 > SQL_TIMEOUT_S` (wall-clock, tính cả giai đoạn fetch) → `OperationalError: interrupted`. | `timeout` |
| 6 | — | `fetchmany(SQL_MAX_ROWS + 1)` → cắt 50 + `truncated`. Không bao giờ chặn. | `ok` |

Lớp 1–2 chạy trước khi mở DB (0 I/O). Lớp 3–4 là phòng thủ chiều sâu: test phải chứng minh **từng lớp tự nó** chặn được (gọi hàm nội bộ bỏ qua lớp 1–2, ví dụ chạy thẳng `ATTACH`/`PRAGMA`/`INSERT` trên connection đã gắn authorizer / mở `mode=ro`).

### 2.4 Lớp 2 — realtime (chi tiết)
Chặn nếu **bất kỳ** điều kiện nào đúng:
- **R1** AST có node `exp.CurrentDate`, `exp.CurrentTime`, `exp.CurrentTimestamp` (hoặc `CurrentDatetime` nếu có). Lưu ý: sqlglot **chuẩn hoá** — `date('now')`, `strftime('%Y','now')`, `datetime()`… có thể thành `CurrentTimestamp`/`Date`/`TimeToStr`/`Anonymous`; đừng chỉ so tên hàm gốc.
- **R2** Bất kỳ string literal nào (ở bất kỳ đâu, kể cả CTE/subquery) có `value.strip().lower() == "now"` → bắt được `'now'`, `'NOW'`, `' now '`, `'Now'`.
- **R3** Gọi `date/time/datetime/julianday/unixepoch` **không đối số**, hoặc `strftime` chỉ có 1 đối số (format) — SQLite hiểu là “bây giờ”.
- **R4** Đối số time-value (đối số 1 của `date/time/datetime/julianday/unixepoch`, đối số 2 của `strftime`, cả hai của `timediff`) chứa node ngoài whitelist {`Column`, `Literal`, `Paren`, `Neg`, `Add`, `Sub`, `Mul`, `Div`, `Cast`, `Null`, các hàm ngày/giờ lồng nhau đã qua R3/R4} → chặn được `date('n' || 'ow')`, `date(lower('NOW'))`, `date((SELECT 'now'))`, `date(char(110,111,119))`.
- **R5** Modifier literal `'localtime'` hoặc `'utc'` (strip/lower) — phụ thuộc múi giờ máy, phá tính tất định.

Khuyến nghị cài đặt: AST (sqlglot) **kết hợp** quét token (`sqlglot.tokenize(query, dialect="sqlite")`: token STRING = now/localtime/utc; token `CURRENT_DATE/TIME/TIMESTAMP`; tên hàm ngày/giờ theo sau ngay bởi `(` `)` hoặc `strftime(<string>)`) để không phụ thuộc cách sqlglot chuẩn hoá.

Rủi ro còn lại (ghi trong README Tuần 6): dữ liệu trong bảng chứa chuỗi `'now'` được truyền động vào hàm ngày qua cột — ngoài threat model (mục tiêu lớp 2 là tất định theo `AS_OF_DATE`, Olist không có giá trị đó).

### 2.5 Ma trận test bắt buộc (`tests/test_sql_server.py`, fixture SQLite nhỏ cùng schema Olist, tạo trong `tmp_path`, trỏ qua `OPS_DB_PATH`/monkeypatch `config.DB_PATH`)

**Phải `blocked`** (kèm `guard_layer` mong đợi):

| Query | layer |
|---|---|
| `DELETE FROM orders` | parse |
| `WITH x AS (SELECT 1) DELETE FROM orders` | parse |
| `INSERT INTO orders(order_id) VALUES ('x')`, `UPDATE orders SET order_status='x'`, `DROP TABLE orders`, `CREATE TABLE t(x)` | parse |
| `SELECT 1; DELETE FROM orders` | parse |
| `ATTACH DATABASE 'x.db' AS x` · `PRAGMA table_info(orders)` · `SELECT * FROM pragma_table_info('orders')` | parse |
| `ATTACH ...`, `PRAGMA ...` chạy thẳng trên connection có authorizer (bỏ qua lớp 1) | authorizer |
| `INSERT ...` chạy thẳng trên connection `mode=ro` không authorizer | readonly |
| `SELECT CURRENT_DATE` · `SELECT current_time` · `SELECT CURRENT_TIMESTAMP` | realtime |
| `SELECT date('now')` · `SELECT DATE('NOW')` · `SELECT datetime( ' now ' )` · `SELECT time('Now')` | realtime |
| `SELECT julianday('now') - julianday(order_purchase_timestamp) FROM orders` | realtime |
| `SELECT strftime('%Y', 'now')` · `SELECT unixepoch('now')` | realtime |
| `SELECT date()` · `SELECT datetime()` · `SELECT strftime('%Y-%m-%d')` | realtime |
| `SELECT date('n' \|\| 'ow')` · `SELECT date(order_purchase_timestamp, 'localtime') FROM orders` | realtime |
| `SELECT * FROM orders WHERE order_purchase_timestamp > date('now', '-30 days')` | realtime |
| `WITH t AS (SELECT date('now') AS d) SELECT d FROM t` · `SELECT * FROM orders WHERE order_id IN (SELECT order_id FROM orders WHERE date('now') > '2018')` | realtime |
| `''` / `'   '` / `'SELEC x'` (cú pháp hỏng) | parse |

**Phải `ok`:** `SELECT date(order_purchase_timestamp) FROM orders` · `SELECT julianday('2018-10-17 17:30:18') - julianday(order_delivered_customer_date) FROM orders` · `SELECT date(order_purchase_timestamp, '+7 days') FROM orders` · `SELECT strftime('%Y-%m', order_purchase_timestamp) FROM orders` · CTE thường · `UNION` · `SELECT * FROM v_order_delivery`.

**Timeout:** `WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c` → `status="timeout"`, `guard_layer="timeout"`, thời gian thực đo được `< SQL_TIMEOUT_S + 1.5s`; event loop không bị block (một coroutine khác chạy song song vẫn tiến triển).

**Truncation:** fixture có ≥ 60 dòng: query trả 60 → `row_count=50`, `truncated=true`; query `LIMIT 50` → `truncated=false`; `LIMIT 51` → `truncated=true`.

**Thiếu DB:** `status="error"`, `error` chứa đường dẫn + lệnh build.

Test chạm DB Olist thật (nếu có) đánh dấu `@pytest.mark.needs_db` (vd. assert `max(order_purchase_timestamp) == AS_OF_DATE`).

### 2.6 Schema `ops.db` (do `data/build_db.py` tạo — fixture test phải dùng cùng tên bảng/cột)
Nguồn: Kaggle `olistbr/brazilian-ecommerce` (CC BY-NC-SA 4.0). **Giữ nguyên tên cột gốc** (kể cả lỗi chính tả `product_name_lenght`, `product_description_lenght`). Chuỗi rỗng → `NULL`. Timestamp lưu `TEXT` dạng `'YYYY-MM-DD HH:MM:SS'` như CSV. Không nạp `olist_geolocation_dataset.csv`.

| Bảng | CSV | Cột (kiểu) | Khoá |
|---|---|---|---|
| `orders` | olist_orders_dataset | order_id TEXT, customer_id TEXT, order_status TEXT, order_purchase_timestamp TEXT, order_approved_at TEXT, order_delivered_carrier_date TEXT, order_delivered_customer_date TEXT, order_estimated_delivery_date TEXT | PK order_id |
| `order_items` | olist_order_items_dataset | order_id TEXT, order_item_id INTEGER, product_id TEXT, seller_id TEXT, shipping_limit_date TEXT, price REAL, freight_value REAL | PK (order_id, order_item_id) |
| `order_payments` | olist_order_payments_dataset | order_id TEXT, payment_sequential INTEGER, payment_type TEXT, payment_installments INTEGER, payment_value REAL | PK (order_id, payment_sequential) |
| `order_reviews` | olist_order_reviews_dataset | review_id TEXT, order_id TEXT, review_score INTEGER, review_comment_title TEXT, review_comment_message TEXT, review_creation_date TEXT, review_answer_timestamp TEXT | **không PK** (review_id trùng trong dữ liệu gốc) |
| `customers` | olist_customers_dataset | customer_id TEXT, customer_unique_id TEXT, customer_zip_code_prefix TEXT, customer_city TEXT, customer_state TEXT | PK customer_id |
| `sellers` | olist_sellers_dataset | seller_id TEXT, seller_zip_code_prefix TEXT, seller_city TEXT, seller_state TEXT | PK seller_id |
| `products` | olist_products_dataset | product_id TEXT, product_category_name TEXT, product_name_lenght INTEGER, product_description_lenght INTEGER, product_photos_qty INTEGER, product_weight_g REAL, product_length_cm REAL, product_height_cm REAL, product_width_cm REAL | PK product_id |
| `category_translation` | product_category_name_translation (cẩn thận BOM ở header) | product_category_name TEXT, product_category_name_english TEXT | PK product_category_name |

Zip code giữ `TEXT` (có số 0 đầu). Vi phạm PK khi nạp → **fail to** (không `INSERT OR IGNORE`).

Index: `orders(customer_id)`, `orders(order_purchase_timestamp)`, `order_items(order_id)`, `order_items(product_id)`, `order_items(seller_id)`, `order_payments(order_id)`, `order_reviews(order_id)`.

Views:
- `v_order_delivery(order_id, customer_id, order_status, order_purchase_timestamp, order_delivered_customer_date, order_estimated_delivery_date, delivery_days, delay_days, is_late)` — `delivery_days = julianday(delivered) - julianday(purchase)`; `delay_days = julianday(delivered) - julianday(estimated)`; `is_late = delivered > estimated` (0/1), `NULL` khi chưa giao. Không dùng `'now'`.
- `v_order_value(order_id, n_items, items_total, freight_total, order_total, payment_total)` — tổng từ `order_items` và `order_payments` tính bằng **subquery/CTE riêng** (không join thẳng 2 bảng gây nhân đôi); `order_total = items_total + freight_total`.

`build_db.py`:
1. Tải: `kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/olist --unzip` (qua API `kaggle`). Không có `kaggle.json` → thoát mã ≠ 0 với hướng dẫn rõ. Tuỳ chọn `--csv-dir <dir>` để dùng CSV tải tay (bỏ qua bước tải).
2. Ghi vào `ops.db.tmp` rồi rename atomically thành `DB_PATH` (không để DB dở dang).
3. `assert max(order_purchase_timestamp) == config.AS_OF_DATE` — lệch → thoát mã ≠ 0, **không** tự sửa hằng.
4. In ra (stdout được phép ở script `data/`): số dòng mỗi bảng + SHA-256 của file `ops.db`.

---

## 3. Dữ liệu luật — `data/fetch_laws.py` → `data/laws/*.jsonl` + `data/SOURCES.md`

### 3.1 Nguồn (hằng `config.LAW_SOURCES`)
| `law` | Văn bản | URL | File |
|---|---|---|---|
| `CDC` | Lei 8.078/1990 (bản compilado) | https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm | `cdc.jsonl` |
| `D7962` | Decreto 7.962/2013 | https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2013/decreto/d7962.htm | `d7962.jsonl` |
| `D6523` | Decreto 6.523/2008 | https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/decreto/d6523.htm | `d6523.jsonl` |

Ghi chú: Decreto 6.523/2008 đã bị **Decreto 11.034/2022 thay thế/revogar**; vẫn dùng vì Olist 2016–2018 (`AS_OF_DATE` 2018) thuộc thời kỳ hiệu lực của nó — `SOURCES.md` phải ghi rõ điều này. Bản CDC compilado chứa cả sửa đổi sau 2018 (vd. Art. 54-A..G năm 2021) — ghi là giới hạn.

### 3.2 Định dạng `data/laws/<file>.jsonl`
UTF-8, mỗi dòng = 1 `LawChunk` (validate được bằng `LawChunk.model_validate_json`), thứ tự theo điều:
```json
{"chunk_id": "CDC-art49", "law": "CDC", "article": "49", "title": "Da Proteção Contratual", "text": "Art. 49. O consumidor pode desistir do contrato, no prazo de 7 dias a contar de sua assinatura ou do ato de recebimento do produto ou serviço, sempre que a contratação de fornecimento de produtos e serviços ocorrer fora do estabelecimento comercial, especialmente por telefone ou a domicílio. Parágrafo único. ...", "source_url": "https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm"}
```
- `chunk_id = f"{law}-art{article}"`, regex `^(CDC|D7962|D6523)-art[0-9]+(-[A-Z])?$`; `article` bỏ `º/°/o`, giữ hậu tố chữ hoa (`54-A`). **Duy nhất** toàn bộ thư mục.
- **1 chunk = 1 Điều trọn vẹn** (caput + parágrafos + incisos + alíneas), whitespace chuẩn hoá, giữ ngắt dòng giữa các khoản bằng `\n`. Không cắt nhỏ, không gộp.
- Chỉ giữ **văn bản đang hiệu lực** trong trang: bỏ nội dung gạch ngang (`<strike>`, `<s>`, `<del>`), bỏ chú thích kiểu “(Redação dada pela Lei nº ...)”, “(Incluído pela ...)”, “(Vide ...)”. Điều mà toàn bộ nội dung là “(Vetado)” / “(Revogado)” → bỏ, đếm vào `SOURCES.md`.
- `title`: tiêu đề Seção/Capítulo gần nhất phía trên (vd. “Da Responsabilidade por Vício do Produto e do Serviço”), không có → `null`.
- Trang planalto có thể mã hoá `windows-1252/iso-8859-1`: decode theo header/meta, kiểm tra không còn ký tự mojibake (`Ã§`, `Ã£`).
- Bắt buộc có: `CDC-art18` … `CDC-art26`, `CDC-art35`, `CDC-art49` (`config.REQUIRED_CDC_ARTICLES`) và ≥ 1 chunk mỗi decreto. Thiếu → `fetch_laws.py` thoát mã ≠ 0.
- HTML gốc lưu `data/raw/laws/` (gitignored). `data/laws/*.jsonl` **được commit**.

### 3.3 `data/SOURCES.md`
Với mỗi văn bản: tên đầy đủ, URL, ngày tải (UTC, ISO), SHA-256 của HTML gốc và của file `.jsonl`, **số chunk thực tế** (+ số điều vetado/revogado bị bỏ), ghi chú hiệu lực (D6523). License: văn bản pháp luật không được bảo hộ bản quyền theo Lei 9.610/1998, Art. 8º, IV. Thêm mục Olist (slug Kaggle, CC BY-NC-SA 4.0, checksum `ops.db` = “pending — cần kaggle.json” cho tới khi build thật).
Con số ~250–350 chunk trong PLAN chỉ là ước lượng — ghi số thật, không cắt nhỏ giả tạo.

---

## 4. `rag_server.py` — `python -m src.mcp_servers.rag_server [--build-index]`

### 4.1 Tool `search_policy(query: str, top_k: int = 5) -> SearchPolicyResult`
```json
{"status": "ok",
 "hits": [{"chunk_id": "CDC-art49", "law": "CDC", "article": "49", "text": "Art. 49. O consumidor pode desistir ...", "score": 0.032787},
          {"chunk_id": "D7962-art5", "law": "D7962", "article": "5", "text": "Art. 5º ...", "score": 0.031746}],
 "error": null}
```
- `query` rỗng/whitespace hoặc `top_k ∉ [1, RAG_TOP_K_MAX=20]` → `status="error"`, `hits=[]`.
- `hits` dài `min(top_k, số chunk)`, sắp `score` giảm dần, hoà → `chunk_id` tăng dần (tất định).

### 4.2 Pipeline
1. **Corpus:** đọc mọi `LAWS_DIR/*.jsonl` → `LawChunk` (validate; lỗi → không khởi động).
2. **BM25** (`rank_bm25.BM25Okapi`, dựng trong RAM lúc khởi động): tokenizer dùng **chung** cho index và query — lowercase → token `\w+` (unicode) → `snowballstemmer.stemmer("portuguese")` → bỏ dấu (NFKD, bỏ combining) sau khi stem. Lấy top `RAG_CANDIDATES=20` (bỏ score ≤ 0).
3. **Vector:** `fastembed.TextEmbedding(EMBED_MODEL, cache_dir=EMBED_CACHE_DIR)`; Qdrant local `QdrantClient(path=QDRANT_PATH)`, collection `br_consumer_law`, distance **Cosine**, point id = `uuid5(NAMESPACE_URL, chunk_id)`, payload = toàn bộ `LawChunk`. Embed `text` (model cắt ở ~128 token — chấp nhận, BM25 bù phần đuôi). Lấy top 20.
   - Neon xác minh `EMBED_MODEL` có trong `TextEmbedding.list_supported_models()`; nếu không có → báo Coordinator (không tự đổi model).
4. **RRF** (tự viết): `score(d) = Σ_r 1 / (RRF_K + rank_r(d))`, `rank` bắt đầu từ 1, `RRF_K = 60`; doc chỉ có ở 1 retriever chỉ cộng 1 hạng tử.
5. BM25 và vector có thể chạy song song (`asyncio.gather` + `to_thread`); kết quả phải tất định.

### 4.3 Vòng đời
- `--build-index`: tải model (vào `EMBED_CACHE_DIR`), **xoá & tạo lại** collection, upsert toàn bộ chunk, log số điểm ra stderr, thoát mã 0. Không khởi động MCP.
- Khởi động server: load corpus + BM25 + model + Qdrant **một lần**. Thiếu index/collection, hoặc tập `chunk_id` trong Qdrant ≠ tập trong `.jsonl` (index cũ) → log lỗi rõ ràng (“run `uv run python -m src.mcp_servers.rag_server --build-index`”) ra stderr và **thoát mã ≠ 0** (client sẽ thấy `tool_unavailable`). Không fallback BM25-only im lặng.
- Qdrant local khoá thư mục: mỗi path chỉ một `QdrantClient` / một process tại một thời điểm (test dùng fixture `scope="module"/"session"`, không chạy song song build-index và server).

### 4.4 Test (`tests/test_rag_server.py`)
- Không cần index (luôn chạy): mọi dòng `data/laws/*.jsonl` validate `LawChunk`; `chunk_id` duy nhất; có đủ điều bắt buộc; không mojibake; tokenizer + RRF (unit, số liệu tay); `top_k`/query sai → `error`.
- `@pytest.mark.needs_index`: 5 câu tiếng Bồ, chunk mong đợi phải nằm trong **top-5** (`top_k=5`). Gợi ý (Neon xác nhận lại với văn bản thật):

| Query | Kỳ vọng |
|---|---|
| “Comprei pela internet e me arrependi, em quantos dias posso desistir da compra?” | `CDC-art49` |
| “Qual o prazo para reclamar de defeito aparente em produto durável?” | `CDC-art26` |
| “O produto veio com defeito e o fornecedor não consertou em 30 dias, quais são meus direitos?” | `CDC-art18` |
| “A loja se recusou a cumprir a oferta anunciada” | `CDC-art35` |
| “Quais informações o site de comércio eletrônico deve mostrar sobre o fornecedor?” | `D7962-art2` |

- `@pytest.mark.network`: test của `fetch_laws` có tải thật.

---

## 5. Test stdio sạch (`tests/test_mcp_stdio_clean.py`)
Spawn server như `mcp_servers.yaml` (`uv run python -m ...` hoặc `sys.executable -m ...`, env trỏ fixture DB), gửi `initialize` → `notifications/initialized` → `tools/list` → `tools/call` (vd. `get_as_of_date`, `run_readonly_sql` hợp lệ + bị chặn), đóng stdin. **Mỗi dòng stdout** phải `json.loads` được và có `"jsonrpc": "2.0"`; không dòng rỗng/lạ. stderr được phép có log. Ca `sql` luôn chạy (fixture DB); ca `rag` đánh dấu `needs_index`. Ngoài ra có thể dùng `mcp.client.stdio.stdio_client` để kiểm tra end-to-end.

---

## 6. DoD Tuần 1 (nguyên văn PLAN §7)
> `pytest` xanh: chặn `DELETE`, `WITH...DELETE`, `ATTACH`, `PRAGMA`, mọi biến thể `'now'`; cắt query ở 3s; `truncated: true` ở dòng 50. `search_policy` trả đúng điều luật cho 5 câu tiếng Bồ. `stdout` MCP sạch 100%.

Diễn giải kiểm được: ma trận §2.5 xanh · §4.4 (5 câu, top-5) xanh khi đã build index · §5 xanh · mọi test thiếu tài nguyên phải **skip có lý do** (marker `needs_db`/`needs_index`/`network`), không pass giả · `uv run ruff check src tests data` sạch.

---

## 7. `src/mcp_client.py` (Tuần 2)

- `class MCPClientManager`: async context manager (`__aenter__` / `__aexit__`) giữ các session MCP stdio bằng `AsyncExitStack`, đọc cấu hình từ `config.MCP_SERVERS_CONFIG` (`mcp_servers.yaml`).
- Mỗi server trong `servers:`:
  - `cwd` được resolve tương đối theo thư mục chứa file YAML; `env` kế thừa `os.environ` ghi đè bởi `env` trong YAML.
  - Nếu `command == "python"`, dùng `sys.executable`; ngược lại giữ nguyên `command`/`args` (ví dụ `uv run python -m ...`).
  - Mỗi server dùng một `AsyncExitStack` riêng (để reconnect độc lập được nếu chết giữa chừng) và đóng sạch trong `__aexit__`.
  - Đo thời gian khởi động từng server vào `self.startup_ms: dict[str, float]`, log ra `stderr` (`logging`). **Không** cộng `startup_ms` vào `latency_ms` của lượt hỏi.
- `async def list_tools(self) -> list[ToolSpec]`: gom toàn bộ tool từ mọi server đang kết nối, lập bảng ánh xạ `tool_name -> server_name` (trùng tên tool giữa 2 server → raise `ValueError`).
- `async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]`:
  - Tool không tồn tại → `{"status": "error", "error": f"unknown tool: {name}"}`.
  - Phân tích `CallToolResult`: ưu tiên `structuredContent` nếu có; nếu không thì `json.loads` phần tử `TextContent.text` đầu tiên.
  - Nếu session/transport chết (`Exception`, `ClosedResourceError`, `McpError`, `TimeoutError` từ tiến trình chết) → **reconnect đúng 1 lần** server đó (đóng stack cũ, mở lại session mới + `initialize`) rồi gọi lại `call_tool` 1 lần. Nếu vẫn lỗi → trả `{"status": "tool_unavailable", "error": f"{server_name}: {exc}"}` (không nuốt exception, không raise ra ngoài).

---

## 8. `src/core/router.py` (Tuần 2)

- `extract_features(messages: list[dict[str, Any]]) -> RouteFeatures`:
  - Lấy nội dung user message mới nhất (và `history_len` = số message không phải `system` trước message user hiện tại).
  - `has_order_id`: khớp 32 ký tự hex Olist (`\b[0-9a-f]{32}\b`, case-insensitive) hoặc mã kiểu τ² (`#W\d+`, `\border[_\s#-]*\d{4,}\b`).
  - `policy_keywords`: từ khoá luật/chính sách PT & EN (`cdc`, `lei`, `decreto`, `artigo`, `art.`, `direito`, `arrependimento`, `garantia`, `prazo`, `devolução`, `devolucao`, `troca`, `defeito`, `vício`, `vicio`, `reembolso`, `cancelamento`, `política`, `politica`, `policy`, `refund`, `return`, `warranty`, `law`, `consumer`, `sac`, `atraso`, `oferta`, `procon`).
  - `needs_aggregation`: dấu hiệu tổng hợp/so sánh PT & EN (`média`, `media`, `total`, `quantos`, `quantas`, `contar`, `soma`, `compar`, `maior`, `menor`, `top `, `ranking`, `por estado`, `por categoria`, `agrupar`, `taxa`, `percentual`, `average`, `sum`, `count`, `compare`, `most`, `least`, `group by`).
  - `write_intent`: dấu hiệu thao tác ghi PT & EN (`cancelar`, `cancele`, `cancela`, `estornar`, `reembolsar`, `devolver`, `trocar`, `alterar`, `modificar`, `abrir chamado`, `solicitar reembolso`, `cancel`, `modify`, `change address`, `exchange`, `return item`, `submit refund`, `refund`).
  - `n_entities`: tổng số thực thể phân biệt phát hiện được (mã đơn, mã khách/sản phẩm/người bán, tên trong ngoặc kép, ngày tháng rõ ràng, số tiền, trích điều luật kiểu `art. 49` / `CDC-art49`).
- `route_turn(messages: list[dict[str, Any]], mode: RoutingMode, *, rng: random.Random | None = None, random_strong_prob: float = config.RANDOM_STRONG_PROB) -> RouteDecision`:
  - `always_small` → `"small"`
  - `always_strong` → `"strong"`
  - `cascade` → `"small"` (luôn thử small trước; leo thang ở `post_verifier` khi lỗi)
  - `random` → `"strong"` nếu `(rng or random).random() < random_strong_prob` else `"small"`
  - `adaptive` → `"strong"` nếu phức tạp (`write_intent` OR (`has_order_id` và `policy_keywords`) OR (`policy_keywords` và `needs_aggregation`) OR `n_entities >= 2` OR `history_len >= 6`), ngược lại `"small"`. Luôn điền `reason`.

---

## 9. `src/core/guard.py` (Tuần 2)

Deterministic, 0 token, chạy **trước** khi chạm tool:
- `is_write_tool(tool_name: str) -> bool`: `True` iff `tool_name.startswith(config.WRITE_TOOL_PREFIXES)`.
- `validate_arguments(tool_call: ToolCall, tool_spec: ToolSpec | None) -> str | None`:
  - Kiểm tra tool tồn tại trong `tool_specs` (`tool_spec is not None`), đủ `required`, không thừa key khi `additionalProperties is False`, khớp kiểu JSON Schema (`string`, `integer` loại trừ `bool`, `number` loại trừ `bool`, `boolean`, `array`, `object`) cùng `enum` / `minimum` / `maximum` / `minLength`. Trả chuỗi lỗi hoặc `None`.
- `has_explicit_user_confirmation(messages: list[dict[str, Any]]) -> bool`:
  - Duyệt lịch sử (bỏ `system`/`tool`) tìm cặp xác nhận hợp lệ: một lượt `assistant` trước đó trình bày/hỏi xác nhận (`?` hoặc các cụm `confirm`, `confirma`, `confirmar`, `deseja prosseguir`, `posso prosseguir`, `tem certeza`, `proceed`, `confirm the`) **nối tiếp ngay** bởi lượt `user` đồng ý rõ ràng (PT/EN: `sim`, `confirmo`, `pode`, `pode prosseguir`, `prosseguir`, `ok`, `de acordo`, `autorizo`, `yes`, `confirm`, `confirmed`, `go ahead`, `proceed`, `sure`, `approved`) và **không** chứa từ phủ định/trì hoãn (`não`, `nao`, `no`, `espera`, `wait`, `never mind`, `stop`, `don't`, `do not`).
- `pre_tool_guard(tool_call: ToolCall, messages: list[dict[str, Any]], tool_specs: dict[str, ToolSpec]) -> GuardDecision`:
  1. Kiểm tra schema trước → lỗi thì `GuardDecision(status="blocked", tool_name=..., rule="schema", reason=...)`.
  2. Nếu `is_write_tool(tool_call.name)` và `not has_explicit_user_confirmation(messages)` → `GuardDecision(status="blocked", tool_name=..., rule="unconfirmed_write", reason=...)` (nhắc agent tóm tắt hành động và hỏi xác nhận khách hàng trước).
  3. Ngược lại → `GuardDecision(status="ok", tool_name=...)`.

---

## 10. `src/core/verifier.py` (Tuần 2)

Deterministic, 0 token:
- `extract_citations_from_text(text: str) -> list[str]`: trích tất cả mã khớp `CHUNK_ID_PATTERN` (giữ thứ tự xuất hiện, khử trùng).
- `verify_tool_result(state: State, latest_tool_name: str, latest_result: dict[str, Any]) -> VerifierVerdict`:
  - `status == "tool_unavailable"` → `action="fail"`, `reasons=["tool_unavailable: ..."]`.
  - `status in {"error", "blocked", "timeout"}` → theo ngân sách retry/mode:
    - Nếu `tier == "small"`: `retries_small < config.RETRY_SMALL` → `"retry"`; ngược lại nếu `routing_mode in {"adaptive", "cascade"}` → `"escalate"`; ngược lại → `"fail"`.
    - Nếu `tier == "strong"`: `retries_strong < config.RETRY_STRONG` → `"retry"`; ngược lại → `"fail"`.
  - Kết quả SQL rỗng bất thường: nếu `latest_tool_name == "run_readonly_sql"`, `status == "ok"`, `row_count == 0`, và `state.route` có `has_order_id=True` (và truy vấn lọc theo mã đơn cụ thể) → retry/escalate 1 lần (`empty_sql_result_for_order_id`) để agent kiểm tra lại tên cột/bảng hoặc query.
  - Ngược lại → `action="ok"`.
- `verify_final_answer(state: State, candidate_answer: str, candidate_citations: list[str]) -> VerifierVerdict`:
  - Nếu `state.parse_error`: trên `small` với `routing_mode in {"adaptive", "cascade"}` → **escalate ngay** (`action="escalate"`, PLAN §4.4); ngược lại theo `_retry_or_escalate`.
  - Nếu `not candidate_answer.strip()` → `_retry_or_escalate(..., "empty_final_answer")`.
  - Tuân thủ trích dẫn (Track B): gom mọi `chunk_id` từ các kết quả `search_policy` (`status == "ok"`) trong `state.tool_results`:
    - Có hit từ `search_policy` mà `candidate_citations` rỗng → `_retry_or_escalate(..., "missing_citations_after_search_policy")`.
    - Có `cid` trong `candidate_citations` không nằm trong tập `chunk_id` trả về ở lượt hiện tại → `_retry_or_escalate(..., f"hallucinated_citation:{cid}")`.
  - Ngược lại → `action="ok"`.

---

## 11. `src/core/policy_engine.py` (Tuần 2)

- Protocol `LLMClient` (`complete(...) -> LLMResponse`) và `ToolExecutor` (`call_tool(name, arguments) -> dict[str, Any]`).
- `OllamaLLMClient`: dùng `httpx.AsyncClient` gọi `{OLLAMA_BASE_URL}/api/chat` (`stream: false`, `think` cấu hình theo model qua `think` / `think_by_model`, `options: {"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX}`, `tools` chuẩn OpenAI). Trích `prompt_eval_count` → `input_tokens`, `eval_count` → `output_tokens`, `cached_input_tokens=0`, đo `latency_ms`. Lỗi parse JSON arguments của tool call → đặt `LLMResponse.parse_error` (không crash).
- `resolve_model(tier, *, small_model=None, strong_model=None) -> str`: ưu tiên override → `config.SMALL_MODEL` / `config.STRONG_MODEL` → `config.OLLAMA_DEV_MODEL` / `config.OLLAMA_STRONG_MODEL`.
- `TRACK_B_SYSTEM_PROMPT`: nêu rõ `config.AS_OF_DATE`, tóm tắt schema `ops.db` + views (`v_order_delivery`, `v_order_value`), bắt buộc dùng `run_readonly_sql` cho dữ liệu đơn hàng, `search_policy` cho luật Brazil và trích dẫn đúng `chunk_id`, cấm gọi tool ghi khi chưa hỏi xác nhận khách.
- `PolicyEngine`: dựng `langgraph.graph.StateGraph(State)` (không dùng checkpointer), gồm 6 node:
  `router` → `agent` → `pre_tool_guard` (`ok` → `execute_tool` → `post_verifier`; `blocked` → `agent` hoặc `finalize` nếu hết ngân sách) | `agent` (`final_answer` / `parse_error` → `post_verifier` → `ok`: `finalize`, `retry`/`escalate`: `agent`, `fail`: `finalize`) → `finalize` (ghi `TraceRecord` qua `src.telemetry`).

---

## 12. `src/telemetry.py` (Tuần 2)

- `compute_cost_usd(llm_calls, pricing=None) -> float | None`: trả `None` nếu `pricing` rỗng hoặc thiếu bất kỳ model nào đã gọi (không fallback về `0.0`).
- `build_trace_record(state, *, pricing=None, now_ms=None) -> TraceRecord`: tổng hợp `trace_id`, `timestamp` UTC ISO-8601, `initial_tier`, `escalated`, `retries`, `steps`, `llm_calls`, `tool_calls`, `guard_blocks`, `verifier_actions`, tổng token, `cost_usd`, `latency_ms`, `status`, `error`.
- `append_trace(record, path=None) -> Path` và `load_traces(path=None) -> list[TraceRecord]`.

---

## 13. `src/cli.py` (Tuần 2)

- CLI bằng `rich` (cấm `print()`).
- Cờ: `-q/--query`, `--mode`, `--model`, `--trace-path`, `--show-trace`, `--task-id`.
- Không truyền `--query` → REPL đa lượt (`exit`/`quit` để thoát), truyền `messages` tường minh giữa các lượt (không dùng checkpointer).

---

## 14. DoD Tuần 2 (nguyên văn PLAN §7)
> `mcp_client.py`, `core/` (`router.py`, `guard.py`, `verifier.py`, `policy_engine.py`), `telemetry.py`, `cli.py`. Chạy Track B trên Ollama.
> CLI trả đúng 5 câu kết hợp SQL + Luật. Cố tình gây lỗi SQL → tự sửa ở lần thử 2. Cố tình gọi tool ghi khi chưa hỏi khách → `pre_tool_guard` chặn trước khi chạm tool. Trace ghi đủ token, latency, escalated.

---

## 15. `PolicyEngine` External-Tool Deferral (Tuần 3 — Track A)

Track A để `tau2.orchestrator.orchestrator.Orchestrator` trực tiếp thực thi tool trên `RetailDB` in-memory, còn `PolicyEngine` giữ nguyên định tuyến per-turn, `pre_tool_guard`, `post_verifier`, escalation và `telemetry`:
- `PolicyEngine.__init__(..., defer_tool_execution: bool = False)`: giữ mặc định `False` để Track B hoạt động y nguyên.
- Graph thêm điều kiện rẽ nhánh ngay sau `START` (`_route_entry`):
  - Nếu `state.pending_tool_call is not None` (đang resume sau khi `Orchestrator` chạy tool xong) → nhảy thẳng vào `"post_verifier"`.
  - Ngược lại (`state.route is None` — đầu lượt user mới) → vào `"router"`.
- Khi `defer_tool_execution=True` và `_node_pre_tool_guard` trả `guard_decision.status == "ok"`, `_route_after_guard` trả `END` (không gọi `_node_execute_tool`, giữ `state.pending_tool_call` và chưa gọi `finalize`).
- Hai helper async trên `PolicyEngine`:
  - `async def start_external_turn(self, messages: list[dict[str, Any]], *, track: Track = "A", task_id: str, turn_index: int = 0, trial: int = 0, routing_mode: RoutingMode | None = None, max_steps: int = config.TAU_MAX_STEPS_PER_TURN, max_llm_calls: int = config.TAU_MAX_LLM_CALLS_PER_TURN) -> State`: chạy đồ thị từ `START` tới khi ra `pending_tool_call` (chờ thực thi ngoài) hoặc `final` (đã qua `finalize` ghi trace).
  - `async def resume_external_turn(self, state: State, tool_call: ToolCall, tool_result: dict[str, Any]) -> State`: cập nhật `steps += 1`, nối `tool_call.name` vào `tool_calls`, nối `tool_result` vào `tool_results`, nối message `role="tool"` vào `messages`, giữ `pending_tool_call=tool_call` rồi `run_state(...)` để `_route_entry` nhảy vào `post_verifier` → `agent` (hoặc `finalize`).

---

## 16. `src/tau_agent.py` (Tuần 3)

- `TauAgentState(BaseModel)`:
  - `messages: list[APICompatibleMessage]` (lịch sử `tau2` để tương thích `get_init_state(message_history)`).
  - `active_turn_state: State | None = None` (lưu `State` đang dở giữa các bước gọi tool trong cùng 1 lượt user).
  - `turn_index: int = 0` (tăng thêm 1 mỗi khi kết thúc 1 lượt `UserMessage`, sau khi `finalize` ghi xong đúng 1 `TraceRecord`).
- `class TauPolicyAgent(HalfDuplexAgent[TauAgentState])`:
  - `__init__(self, tools: list[Tool], domain_policy: str, *, routing_mode: RoutingMode = config.ROUTING_MODE, small_model: str | None = None, strong_model: str | None = None, small_think: bool | None = None, strong_think: bool | None = None, llm_client: LLMClient | None = None, trace_path: Path | None = None, task_id: str = "tau2", trial: int = 0, seed: int | None = None, max_steps_per_turn: int = config.TAU_MAX_STEPS_PER_TURN, max_llm_calls_per_turn: int = config.TAU_MAX_LLM_CALLS_PER_TURN, llm: str | None = None, llm_args: dict | None = None)`
  - Dùng `OllamaLLMClient(think=False, think_by_model=...)` khi `llm_client is None` (mặc định `TAU_SMALL_THINK=False` cho small, `TAU_STRONG_THINK=True` cho strong) và `PolicyEngine(..., defer_tool_execution=True, small_model=small_model or config.SMALL_MODEL or config.TAU_SMALL_MODEL, strong_model=strong_model or config.STRONG_MODEL or config.TAU_STRONG_MODEL, trace_path=trace_path)`.
  - System prompt gộp `domain_policy` của `tau2` với quy tắc Track A: luôn tra cứu thông tin qua tool đọc trước khi kết luận; trước mọi hành động ghi (`cancel_*`, `modify_*`, `return_*`, `exchange_*`), phải tóm tắt chi tiết và hỏi xác nhận rõ ràng (yes/no) của khách hàng; trả lời bằng tiếng Anh rõ ràng, trung thực.
  - Quy tắc chuyển đổi:
    - `tau_tool_to_spec(tool: Tool) -> ToolSpec`: đọc `tool.openai_schema["function"]` (`name`, `description`, `parameters`).
    - `tau_messages_to_openai(messages: list[Message]) -> list[dict[str, Any]]`: chuyển `SystemMessage` / `UserMessage` / `AssistantMessage` / `ToolMessage` sang format OpenAI chat; nếu `AssistantMessage` có `tool_calls` thì giữ `tool_calls` và đặt `content=""` (hoặc `None` tùy serializer).
    - `tool_message_to_result_dict(msg: ToolMessage) -> dict[str, Any]`: nếu `msg.error` là `True` hoặc nội dung bắt đầu bằng `"Error:"` → `{"status": "error", "error": msg.content or "tool error"}`; ngược lại → `{"status": "ok", "output": msg.content or ""}`.
  - Định tuyến & guard per-turn:
    - Khi nhận `UserMessage`: gọi `PolicyEngine.start_external_turn(...)` — `router` chạy **đúng 1 lần** cho lượt user đó.
    - Khi nhận `ToolMessage` hoặc `MultiToolMessage`: gọi `PolicyEngine.resume_external_turn(...)` trên `active_turn_state` (nếu `MultiToolMessage`, nối các kết quả tương ứng hoặc resume tuần tự).
    - Nếu `pre_tool_guard` chặn (`schema` hoặc `unconfirmed_write`), feedback quay lại `agent` bên trong `PolicyEngine` trước khi trả về `Orchestrator`; **tool ghi chưa được khách xác nhận không bao giờ lọt ra `Orchestrator`**.
    - Nếu trả `AssistantMessage` chứa `tool_calls`: đặt `content=None` (theo `validate_message_format_default` của `tau2`: cấm vừa có `content` vừa có `tool_calls`).
    - Nếu trả `AssistantMessage` text cho user: đảm bảo `content` không rỗng (`FinalAnswer.status == "failed"` và `answer == ""` → trả thông báo xin lỗi an toàn để không vi phạm `Orchestrator`, nhưng giữ nguyên `status="failed"` + `error` trong `TraceRecord`), xóa `active_turn_state = None`, tăng `turn_index += 1`.
  - Hỗ trợ `set_seed(seed)` (dùng `random.Random(seed)` cho `routing_mode="random"`).
  - Bọc gọi async an toàn khi chạy trong thread hoặc khi event loop đang chạy (`_run_async`), và `src/telemetry.py` (`append_trace`) dùng `threading.Lock` khi ghi JSONL.
- Factory & đăng ký:
  - `create_tau_policy_agent(tools: list[Tool], domain_policy: str, **kwargs: Any) -> TauPolicyAgent`
  - `register_tau_policy_agent(name: str = "mcp_ops_policy_agent") -> str` (idempotent: không lỗi nếu đã đăng ký).

---

## 17. `data/fetch_tau2.py`, `eval/splits.py`, `eval/run_tau_eval.py` (Tuần 3)

- **`data/fetch_tau2.py`:** CLI (`uv run python -m data.fetch_tau2`) clone `config.TAU2_BENCH_REPO` vào `data/raw/tau2-bench`, checkout `config.TAU2_BENCH_COMMIT`, xác nhận `LICENSE` và `data/tau2/domains/retail/{db.json,policy.md,tasks.json,split_tasks.json}` tồn tại, in số task và commit SHA. Thiếu `git` / lỗi mạng → thoát mã ≠ 0 với thông báo rõ.
- **`eval/splits.py`:**
  - `build_retail_splits(all_task_ids: Sequence[str], *, seed: int = config.TAU_SPLIT_SEED, total_tasks: int = config.TAU_TOTAL_TASKS, dev_size: int = config.TAU_DEV_SIZE, test_size: int = config.TAU_TEST_SIZE, pilot_size: int = config.TAU_PILOT_SIZE) -> dict[TauSplit, list[str]]`:
    - Sắp xếp tăng dần `all_task_ids` (theo số nguyên nếu tất cả là chữ số, ngược lại theo chuỗi) trước khi shuffle với `random.Random(seed)` → chọn `total_tasks = 50` task, tách cứng `dev` (`15`), `test` (`35`), và `pilot = dev[:5]`.
    - Bất biến: `dev ∩ test == ∅`, `len(dev) == 15`, `len(test) == 35`, `pilot ⊂ dev`, `len(pilot) == 5`.
  - `get_split_task_ids(split: TauSplit, *, task_split_name: str = config.TAU_TASK_SPLIT) -> list[str]`.
- **`eval/run_tau_eval.py`:**
  - CLI (`uv run python -m eval.run_tau_eval`):
    - `--split`: `pilot | dev | test` (mặc định `pilot`)
    - `--modes`: danh sách `RoutingMode` cách nhau bằng dấu phẩy (mặc định `always_small,always_strong,adaptive`)
    - `--num-trials`: số trial mỗi task (mặc định `1`)
    - `--max-concurrency`: mặc định `1` (Ollama 1 GPU)
    - `--small-model`, `--strong-model`, `--small-think` / `--no-small-think`, `--strong-think` / `--no-strong-think`, `--user-llm` (mặc định từ `config.TAU_*`)
    - `--output-dir` (mặc định `config.TAU_EVAL_DIR`), `--trace-path` (mặc định `config.TRACES_PATH`), `--no-resume`
  - Thiết lập `os.environ["TAU2_DATA_DIR"] = str(config.TAU2_DATA_DIR)` và `os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")`; nếu thiếu dữ liệu retail → báo lỗi rõ ràng kèm lệnh `uv run python -m data.fetch_tau2` và thoát mã ≠ 0.
  - `UserSimulator` dùng `llm_args={"temperature": 0.0, "api_base": config.OLLAMA_BASE_URL, "think": False, "num_ctx": config.OLLAMA_NUM_CTX}` khi model bắt đầu bằng `"ollama"` (tắt thinking của `qwen3` qua LiteLLM).
  - Chấm điểm tất định $0: `normalize_task_for_deterministic_eval(task)` deep-copy `task` và đổi `RewardType.NL_ASSERTION -> RewardType.COMMUNICATE` (loại trùng, giữ thứ tự) trong `reward_basis` (vì `tau2@65e418bb` gắn `NL_ASSERTION` gọi OpenAI `gpt-5.4-mini`), sau đó mỗi `(task_id, routing_mode, trial)` chạy `Orchestrator` + `run_simulation(..., evaluation_type=EvaluationType.ALL, communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING))` trong `asyncio.Semaphore(max_concurrency)`, trích `reward` và `reward_info.db_check.db_match`, tổng hợp số liệu từ `TraceRecord` khớp `(task_id, routing_mode, trial)` trong `trace_path`, ghi ngay 1 dòng `TauTaskRunRecord` vào `<output_dir>/<split>_runs.jsonl` (checkpoint resume bỏ qua bộ ba đã có).
  - Công thức `TauModeSummary`: với mỗi task $i$ có $n$ trial và $c_i$ lần pass (`reward >= 1.0 - 1e-9`), $\text{pass}^1 = \frac{1}{M}\sum_i \frac{c_i}{n}$ và $\text{pass}^k = \frac{1}{M}\sum_i \frac{\binom{c_i}{k}}{\binom{n}{k}}$ ($k = \text{num\_trials}$). Ghi `<output_dir>/<split>_summary.json` (kèm block `config` ghi rõ `small_model`, `strong_model`, `small_think`, `strong_think`, `user_llm`) và in bảng `rich` (cấm `print()`).

---

## 18. DoD Tuần 3 (PLAN §7 + commit `683320f`)
> `tau_agent.py` cắm Core Policy Engine vào `tau2-bench` (`retail`), khóa split 50 task (15 dev / 35 test + 5 pilot ⊂ dev). Chạy thành công pilot 5 task trên Ollama local (`qwen3:4b-instruct` với `think=False` + `qwen3:14b` với `think=True`, `UserSimulator = qwen3:14b` với `think=False`, co-resident 13.9 GB / 16 GB VRAM tại `num_ctx=8192`) với chấm điểm DB hash thật, ghi đủ trace token/latency/escalated/guard, và kiểm tra sanity `always_strong` vs `always_small` cùng dự toán thời gian chạy Tuần 4–5.
