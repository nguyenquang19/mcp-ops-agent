# Kế hoạch 1 (Bản Chốt) — Repo A: `mcp-ops-agent`

**Reliable Customer-Ops Agent & Cascading Model Router**

- **Thư mục dự án:** `E:\CV\project 1`
- **Nguyên tắc:** Chạy thật, nhẹ hạ tầng, không vẽ vời. Khối lượng 6–9 giờ/tuần × 6 tuần, chạy song song Kế hoạch 2 (Repo B).

---

## 0. Thiết lập điều phối Swarm (Đã chốt với người dùng)

Phần này dành cho Coordinator khi khởi động `/swarm` ở cuộc trò chuyện mới trong workspace `E:\CV\project 1`:

### Vai trò & Model
- **Coordinator (Opus — `claude-opus-5-5-high`):** Kiểm soát toàn bộ tiến độ, chất lượng và quyết định kiến trúc; khóa contract trước; duyệt cuối các phần trọng yếu (`guard.py`, `verifier.py`, tách 15 dev / 35 test, harness τ², sanity check).
- **Hai worker code & review chéo:**
  - **Gemini 4 Neon (`gemini-4-neon-high`)**
  - **Gemini 4 Carbon (`gemini-4-carbon-high`)**
- **Nguyên tắc làm việc:**
  1. Cả Carbon và Neon đều viết code, mỗi model giữ module độc lập (tuyệt đối không để hai worker sửa chung một file; dùng `workspace:"share"` cho các author chạy song song).
  2. **Review chéo bắt buộc:** Model viết code không tự duyệt code của mình — Neon review code Carbon và Carbon review code Neon. Opus duyệt cuối trước khi chốt bước.
  3. **Contract-first:** Khóa xong `CLAUDE.md`, `SPEC.md`, `pyproject.toml`, `mcp_servers.yaml`, `src/config.py`, `src/schemas.py` trước khi thả các worker code song song.

### Phạm vi đợt Swarm đầu tiên: Chỉ Tuần 1
Để kiểm soát quota và chất lượng, đợt đầu **chỉ triển khai và nghiệm thu Tuần 1**:
1. **Bước 0 — Contract & khung repo** (1 worker dùng `claude-opus-5-5-high`, Coordinator duyệt):
   - `CLAUDE.md`, `SPEC.md`, `pyproject.toml`, `Makefile`, `mcp_servers.yaml`, `src/config.py`, `src/schemas.py`.
2. **Bước 1 — Code song song (sau khi Bước 0 xong):**
   - **Worker Carbon (`gemini-4-carbon-high`):** `data/build_db.py`, `src/mcp_servers/sql_server.py` (6 lớp read-only SQLite guard + `asyncio.to_thread`), `tests/test_sql_server.py`, `tests/test_mcp_stdio_clean.py`.
   - **Worker Neon (`gemini-4-neon-high`):** `data/fetch_laws.py`, `data/laws/` (chunk theo Điều), `data/SOURCES.md`, `src/mcp_servers/rag_server.py` (Hybrid BM25 tiếng Bồ + Qdrant local + RRF k=60 + fastembed), `tests/test_rag_server.py`.
3. **Bước 2 — Review chéo & sửa lỗi:**
   - Carbon kiểm duyệt toàn bộ PR/diff của Neon; Neon kiểm duyệt toàn bộ PR/diff của Carbon.
   - Author tự sửa các lỗi reviewer chỉ ra.
4. **Bước 3 — Nghiệm thu DoD Tuần 1 (Opus):**
   - `pytest` xanh toàn bộ: chặn `DELETE`, `WITH...DELETE`, `ATTACH`, `PRAGMA`, mọi biến thể `'now'`; cắt query ở 3s; `truncated: true` ở dòng 50; `search_policy` trả đúng điều luật cho 5 câu tiếng Bồ; `stdout` MCP sạch 100% (chỉ JSON-RPC hợp lệ).

### Những việc người dùng tự làm (Agent không làm thay)
1. **Chấm tay 10 mẫu** để đo độ đồng thuận (Cohen's kappa / % agreement) với `judge.py` (Tuần 4).
2. **API key, Kaggle credentials (`kaggle.json`), và ngân sách thật ($15–$35)** cho pilot và các lượt chạy chốt số.
3. **Ra lệnh chạy chốt số 420 lượt trên tập test** (Tuần 5), đảm bảo đóng băng code trước khi chạy và không sửa code sau khi chạy.
4. **Duyệt truy cập mạng** khi tải dữ liệu (Kaggle Olist, `tau2-bench`, văn bản luật Brazil, model `fastembed`).

---

## 1. Mục tiêu & Cách chứng minh

Xây một lõi agent vận hành đơn hàng (tra cứu, đổi/trả/hủy, tuân thủ chính sách) đáp ứng 2 tính chất:
- **Đáng tin cậy:** Pre-tool Guard và Post-tool Verifier deterministic bắt lỗi trước khi ghi DB hoặc trả kết quả; mọi lỗi lộ rõ qua trường `status`, không có fallback im lặng.
- **Tối ưu chi phí:** Router định tuyến theo từng lượt (per-turn) — lượt dễ dùng model nhỏ, lượt khó hoặc gặp lỗi thì leo thang lên model mạnh.

| Track | Dữ liệu | Giao diện Tool | Chứng minh điều gì |
|---|---|---|---|
| **Track A: Benchmark chuẩn (trục chính)** | τ²-bench retail | Cắm trực tiếp vào Agent interface của τ² (dùng chung Core Policy Engine) | Độ tin cậy (`pass^1`, `pass^3`) và chi phí so với baseline công khai & random cùng chi phí |
| **Track B: Dữ liệu thật & Điểm nối Repo B** | Olist (~100k đơn thật) + Luật tiêu dùng Brazil | MCP stdio đọc từ `mcp_servers.yaml` | Chịu được dữ liệu bẩn quy mô thật, đa ngôn ngữ, 6 lớp SQL guard, và sẵn sàng để Repo B bọc ngoài |

---

## 2. Dữ liệu

### Track A — τ²-bench retail
- Repo `sierra-research/tau2-bench` (pin commit cố định, đọc kỹ `LICENSE`, không copy dữ liệu benchmark vào repo).
- Domain `retail` gồm policy, tool đọc/ghi DB đơn hàng và User Simulator đa lượt; chấm tự động bằng trạng thái DB cuối và chuỗi hành động.
- Dùng 50 task retail cố định (bản text), tách cứng **15 dev / 35 test**, chạy lặp `--num-trials` có resume.

### Track B — Olist + Luật Brazil (Ngôn ngữ truy vấn: Tiếng Bồ Đào Nha)
- **Structured (`ops.db`):** Olist Brazilian E-Commerce (Kaggle `olistbr/brazilian-ecommerce`, CC BY-NC-SA 4.0) — ~100k đơn (2016–2018), 8 bảng (`orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`, `products`, `category_translation`).
  - `data/build_db.py`: Kaggle CLI → `ops.db` (SQLite) → tạo index + view `v_order_delivery`, `v_order_value` → in SHA-256 checksum. Không commit file `.db`.
  - `AS_OF_DATE` cố định = `max(order_purchase_timestamp)`, khóa trong `config.py` và đưa vào system prompt.
- **Unstructured (`data/laws/`):** Văn bản luật Brazil chính thức (không bị bản quyền theo Lei 9.610/1998 Điều 8): Lei 8.078/1990 (CDC: Điều 18–26, 35, 49), Decreto 7.962/2013, Decreto 6.523/2008. Chunk theo từng Điều (`chunk_id` dạng `CDC-art49`), tổng ~250–350 chunk, commit bản đã làm sạch vào repo.
- **Giới hạn ghi rõ trong README:**
  - Olist không có bảng hoàn tiền → Track B tính quyền đổi/trả bằng cách áp luật lên ngày giao thật; thao tác ghi trên Track B chỉ dùng cho server mô phỏng `ops_actions_server.py` (chạy trên bảng nhật ký yêu cầu tách biệt để phục vụ demo Repo B, không chế dữ liệu lịch sử Olist).
  - Olist đã ẩn danh → bảng `customers_canary` phục vụ test rò rỉ PII cho Repo B được gắn nhãn rõ là test fixture.

---

## 3. Tech Stack

| Thành phần | Chốt dùng |
|---|---|
| Runtime & Quản lý gói | Python 3.11+, `uv`, `pydantic` v2 |
| Orchestration | `langgraph` `StateGraph` (`ainvoke`), truyền `messages` tường minh giữa các lượt (không dùng checkpointer) |
| Giao thức Tool (Track B) | `mcp` Python SDK, transport `stdio`; command đọc từ `mcp_servers.yaml` |
| SQL Guard | `sqlglot` + SQLite `mode=ro` + `set_authorizer` + `set_progress_handler` (chạy trong `asyncio.to_thread`) |
| RAG | `qdrant-client` (local file) + `rank-bm25` (`snowballstemmer` tiếng Bồ Đào Nha) + RRF (`k=60`) tự viết |
| Embedding | `fastembed` (model đa ngôn ngữ hỗ trợ tiếng Bồ, chọn từ `list_supported_models()`, tải sẵn lúc build) |
| LLM | Phương án $0 local trên RTX 5060 Ti 16 GB VRAM (Ollama): `qwen3.5:9b` (dev Track B), cặp cascading **`qwen3:4b-instruct`** (small, `think=False`, ~3.9 GB VRAM) + **`qwen3:14b`** (strong, `think=True`, ~10.0 GB VRAM) cho Tuần 3–5 (tổng 13.9 GB, nằm đồng thời trong 16 GB VRAM với `num_ctx=8192`) |
| Observability & UI | `telemetry.py` → `logs/traces.jsonl` + CLI `rich` |

---

## 4. Thiết kế lõi

### 4.1 Kiến trúc dùng chung Core Policy Engine

```text
                  ┌─────────────────────────────────────────────┐
                  │   Core Policy Engine (LangGraph / Async)    │
                  │  router → agent → pre_guard → post_verifier │
                  └───────────┬─────────────────────┬───────────┘
                              │                     │
      Track A (tau_agent.py)  │                     │  Track B (mcp_client.py + mcp_servers.yaml)
      Cắm vào τ² Orchestrator │                     ▼
      (τ² thực thi tool/DB)   │      ┌──────────────┼──────────────┐
                              ▼      ▼              ▼              ▼
                         τ² Retail   sql_server.py  rag_server.py  ops_actions_server.py
                         Env (RAM)   (6-layer RO)   (Hybrid RRF)   (Write fixture cho Repo B)
```

### 4.2 Ba MCP Server cho Track B & Điểm nối Repo B
- **`sql_server.py`:** Cung cấp `get_schema()`, `run_readonly_sql(query)`, `get_as_of_date()`. Chạy `sqlite3` trong `asyncio.to_thread` với **6 lớp bảo vệ**:
  1. `sqlglot.parse(query, dialect="sqlite")`: đúng 1 statement, gốc là `Select` (cho phép CTE).
  2. Chặn toàn bộ biến thể thời gian thực trong AST: `CURRENT_DATE`, `CURRENT_TIME`, `CURRENT_TIMESTAMP`, và literal `'now'` trong `date`/`datetime`/`time`/`julianday`/`strftime`/`unixepoch`.
  3. Mở DB qua `file:ops.db?mode=ro`, `uri=True`.
  4. `set_authorizer`: chỉ cho phép `SELECT` / `READ` / `FUNCTION`; chặn `ATTACH`, `PRAGMA`.
  5. `set_progress_handler`: cắt cứng sau 3 giây CPU/wall-clock.
  6. `fetchmany(50)` và trả thêm `truncated: true` (không viết lại SQL chèn `LIMIT`).
- **`rag_server.py`:** Cung cấp `search_policy(query, top_k=5)` chạy song song BM25 (Portuguese stemmer) + Vector Qdrant local → RRF (`k=60`) → trả `{chunk_id, law, article, text, score}`. Load model và index một lần khi khởi động.
- **`ops_actions_server.py`** (Nhẹ, ~80 dòng — viết ở Tuần 6 cho Demo Repo B): Cung cấp tool ghi mô phỏng `submit_refund_ticket(order_id, reason, amount)` ghi vào file JSONL tạm, giúp Repo B có đầy đủ tool ghi qua stdio để chặn/hỏi duyệt khi demo ghép 2 repo.
- **Quy tắc stdio bắt buộc:** Cấm tuyệt đối `print()` ra `stdout`; toàn bộ log đi ra `stderr`/file. Có unit test kiểm tra `stdout` chỉ chứa JSON-RPC hợp lệ.

### 4.3 `mcp_client.py`
- Mở session một lần bằng `AsyncExitStack`, giữ suốt lượt chạy. Log riêng thời gian khởi động server, không cộng vào latency câu hỏi.
- Server chết → reconnect tối đa 1 lần → lỗi tiếp trả `status="tool_unavailable"`.

### 4.4 Luồng ra quyết định (Core Policy Engine)

```text
[Turn input] → router (per-turn) → agent (LLM) → pre_tool_guard ─┬─ blocked (chưa xác nhận ghi / sai schema) → agent (retry/escalate)
                                                                 ├─ tool_call hợp lệ → execute_tool (τ² hoặc MCP) → post_verifier
                                                                 └─ final_answer → post_verifier ─┬─ ok → finalize
                                                                                                  ├─ retry (cùng model) → agent
                                                                                                  ├─ escalate (strong) → agent
                                                                                                  └─ hết ngân sách → finalize (status=failed)
```

- **Ngân sách mỗi lượt (per-turn) & mỗi task:**
  - Retry trên small: `1` | Retry trên strong (sau escalate): `1` | Schema/JSON vỡ trên small: escalate ngay.
  - `max_steps` (tool calls): `6` cho Track B; theo giới hạn chuẩn của τ² cho Track A.
  - Tối đa `8` LLM calls / câu ở Track B.
- **`router` (rule-based, chạy per-turn, ghi đầy đủ feature vào trace):**
  - Feature: có `order_id`, từ khóa policy/luật, số thực thể, yêu cầu tổng hợp/so sánh, ý định ghi (hủy/đổi/trả/hoàn tiền), độ dài lịch sử hội thoại.
  - 5 mode (đấu loại trên dev, chốt 4 mode trên test): `always_small` · `always_strong` · `random` (cost-matched theo tỷ lệ gọi strong của mode thắng cuộc) · `adaptive` (định tuyến ngay từ đầu + escalate khi guard/verifier fail) · `cascade` (luôn thử small trước, fail mới escalate).
- **`pre_tool_guard` (Deterministic, chạy TRƯỚC khi gọi tool, 0 token):**
  - Kiểm tra tham số tool khớp Pydantic schema.
  - Chặn hành động ghi chưa xác nhận: Nếu tool thuộc nhóm ghi (`cancel_*`, `modify_*`, `return_*`, `exchange_*`, `submit_refund_ticket`) mà trong lịch sử hội thoại chưa có lượt assistant trước đó trình bày tóm tắt & hỏi xác nhận kèm phản hồi đồng ý của khách → chặn tuyệt đối trước khi gửi tới tool, trả phản hồi nội bộ bắt agent hỏi xác nhận khách trước.
- **`post_verifier` (Deterministic, 0 token):**
  - Lỗi thực thi: SQL lỗi, sai cột, kết quả rỗng bất thường khi đã có `order_id` cụ thể.
  - Lỗi tuân thủ (Track B): thiếu `citations` dù đã gọi `search_policy`; `chunk_id` không tồn tại trong kết quả tool của lượt hiện tại.
  - Giới hạn ghi rõ trong README: Verifier không phát hiện được câu SQL đúng cú pháp nhưng sai logic nghiệp vụ.
- **`finalize`:** Lấy token từ trường `usage` (tách input/cached/output), tính chi phí USD theo bảng giá có ghi ngày tra trong `config.py`, đo latency, ghi 1 dòng JSONL vào `logs/traces.jsonl`.

---

## 5. Thiết kế Đánh giá

### Track A — τ²-bench retail
- Tách tập: **15 task dev** (tinh chỉnh router, prompt, chọn giữa `adaptive` vs `cascade`) · **35 task test** (chỉ chạy 1 lần lúc chốt số, không chỉnh gì sau đó).
- Chốt số trên test: 4 mode (`always_small`, `always_strong`, `random`, `router_winner`) × `k=3` (420 lượt, chạy song song async có checkpoint resume).
- User Simulator: Chạy local trên Ollama, cố định 1 model duy nhất cho mọi mode (vd. `qwen3:14b` hoặc `qwen3.5:9b`). Ghi rõ trong bảng và README là chạy open-weights local trên RTX 5060 Ti 16 GB nên không so sánh trực tiếp điểm tuyệt đối với leaderboard dùng model API thương mại.
- Metric: `pass^1`, `pass^3`, tổng token & tỷ lệ gọi `strong` (%), P50/P95 latency & thời gian GPU/task, escalation rate, đường cong Latency/Compute–Quality (kèm chi phí quy đổi API serverless tương đương nếu bật bảng giá tham chiếu), paired bootstrap 95% CI (`temperature=0`).
- **Sanity Check:** Kết quả `always_strong` (`qwen3:14b`, `think=True`) trên dev/test phải vượt rõ rệt `always_small` (`qwen3:4b-instruct`, `think=False`) và hợp lý theo độ khó task; lệch hoặc rớt bất thường → coi là bug harness/prompt, dừng và sửa trước khi công bố.

### Track B — Olist + Luật Brazil (30 câu tiếng Bồ Đào Nha)
- Cơ cấu: 10 SQL · 8 Luật · 12 Kết hợp (trong đó 6 câu lấy nguyên văn review 1–2 sao thật từ Olist làm input). Chia **10 dev / 20 test**.
- Đáp án SQL do `compute_gold.py` chạy `gold_sql` sinh ra (LLM không viết đáp án).
- `retrieval_eval.py` ($0): So sánh Recall@5 và MRR giữa BM25 (Portuguese stemmer), Vector, và Hybrid RRF.
- `judge.py`: Chỉ chấm faithfulness, dùng model khác họ với Qwen (vd. Ollama `gemma3:12b` / `llama3.1:8b` hoặc Google AI Studio Free Tier, $0), báo cáo tỷ lệ đồng thuận (Cohen's kappa hoặc % agreement) với 10 mẫu chấm tay.
- Chạy đối chứng `always_strong` và `router_winner` trên 20 câu test.

### Ngân sách ($0 Local Inference) & `docs/FAILURE_ANALYSIS.md`
- **Chiến lược $0 (đã chốt cho Tuần 3–5):** Chạy toàn bộ bằng Ollama local trên RTX 5060 Ti 16 GB VRAM (`small = qwen3:4b-instruct` tắt `<think>`, `strong = qwen3:14b` bật `<think>`, tổng ~13.9 GB VRAM tại `num_ctx=8192`; không cần API key trả phí). Ở Tuần 3 vẫn chạy pilot 5 task τ² để đo token/task, tốc độ xử lý thật (giây/task) và kiểm chứng khoảng cách chất lượng giữa `4b-instruct` và `14b (think=True)` (và có thể giảm `k` xuống 2 nếu tổng thời gian chạy 420 lượt vượt ngưỡng mong muốn, nhưng không giảm 35 task test).
- `docs/FAILURE_ANALYSIS.md`: Phân loại lỗi theo 7 nhóm (Policy violation · Sai tool/tham số · Ghi chưa xác nhận · SQL logic · Retrieval miss · Routing miss · Hallucination) và mổ xẻ 8–10 ca lỗi thật kèm trích đoạn `traces.jsonl`.

---

## 6. Cấu trúc thư mục

```text
mcp-ops-agent/
├── CLAUDE.md                 # Scope freeze, Contract-first, No silent fallback
├── SPEC.md
├── README.md
├── pyproject.toml
├── Makefile                  # make data | index | test | eval-a | eval-b | demo
├── mcp_servers.yaml          # Khai báo command chạy MCP server Track B (điểm kẹp Repo B)
├── Dockerfile
├── data/
│   ├── build_db.py
│   ├── fetch_laws.py
│   ├── laws/                 # Luật Brazil đã làm sạch, chunk theo Điều (commit)
│   └── SOURCES.md            # Nguồn, license, ngày tải, SHA-256 checksum
├── src/
│   ├── config.py             # ROUTING_MODE, AS_OF_DATE, bảng giá, ngân sách retry
│   ├── schemas.py            # State, GuardDecision, FinalAnswer, TraceRecord
│   ├── core/
│   │   ├── router.py         # Per-turn rule router (5 mode)
│   │   ├── guard.py          # Pre-tool guard (chặn ghi chưa xác nhận, check schema)
│   │   ├── verifier.py       # Post-tool / final answer verifier
│   │   └── policy_engine.py  # Core LangGraph dùng chung cho Track A & B
│   ├── mcp_servers/
│   │   ├── sql_server.py     # 6-layer read-only SQLite guard
│   │   ├── rag_server.py     # Hybrid BM25 (PT) + Qdrant local + RRF
│   │   └── ops_actions_server.py # Write fixture cho demo Repo B (Tuần 6)
│   ├── mcp_client.py         # AsyncExitStack session persistence + 1x reconnect
│   ├── tau_agent.py          # Adapter cắm Core Policy Engine vào τ²-bench
│   ├── telemetry.py          # JSONL trace logger
│   └── cli.py                # CLI demo bằng rich
├── eval/
│   ├── olist_golden.jsonl    # 30 câu tiếng Bồ (kèm bản dịch EN cho docs)
│   ├── compute_gold.py
│   ├── retrieval_eval.py
│   ├── run_olist_eval.py     # Resume checkpoint sau từng câu
│   ├── run_tau_eval.py       # Gọi τ² async, gom kết quả theo mode + bootstrap CI
│   ├── judge.py
│   └── plot_results.py
├── tests/
└── docs/
    ├── PLAN.md
    └── FAILURE_ANALYSIS.md
```

---

## 7. Lộ trình 6 tuần (Tổng: 46–54 giờ)

| Tuần | Công việc chính | Giờ | Tiêu chí hoàn thành (DoD) |
|---|---|---|---|
| **Tuần 1** | `CLAUDE.md`, `SPEC.md`, `schemas.py`. `build_db.py`, `fetch_laws.py`. `sql_server.py` (6 lớp guard + `to_thread`), `rag_server.py`. | 8–9h | `pytest` xanh: chặn `DELETE`, `WITH...DELETE`, `ATTACH`, `PRAGMA`, mọi biến thể `'now'`; cắt query ở 3s; `truncated: true` ở dòng 50. `search_policy` trả đúng điều luật cho 5 câu tiếng Bồ. `stdout` MCP sạch 100%. |
| **Tuần 2** | `mcp_client.py`, `core/` (`router.py`, `guard.py`, `verifier.py`, `policy_engine.py`), `telemetry.py`, `cli.py`. Chạy Track B trên Ollama. | 8–9h | CLI trả đúng 5 câu kết hợp SQL + Luật. Cố tình gây lỗi SQL → tự sửa ở lần thử 2. Cố tình gọi tool ghi khi chưa hỏi khách → `pre_tool_guard` chặn trước khi chạm tool. Trace ghi đủ token, latency, escalated. |
| **Tuần 3** | Đọc Agent Guide của τ²-bench, viết `tau_agent.py` cắm Core vào τ². Pilot 5 task bằng API thật (bật prompt caching). | 8–9h | 5 task chạy hết có điểm DB hash, đo được token/task và chi phí thật → chốt cặp model & ngân sách. Nếu vướng tích hợp quá 4 giờ → chuyển phương án dự phòng (`tau-bench` v1). |
| **Tuần 4** | Track B: chốt 30 câu tiếng Bồ + `compute_gold.py` + `retrieval_eval.py` + `judge.py` (đối chiếu 10 mẫu chấm tay). Track A: chạy 15 task dev đủ 5 mode để chỉnh router và chọn giữa `adaptive` vs `cascade`. | 8–9h | Có bảng Recall@5/MRR (BM25 vs Vector vs Hybrid), độ đồng thuận judge vs tay, và bảng kết quả dev chốt 1 kiến trúc router thắng cuộc. Đóng băng code trước Tuần 5. |
| **Tuần 5** | Chốt số: Track A 35 task test × 4 mode × `k=3` (420 lượt); Track B 20 câu test × 2 mode. Viết `docs/FAILURE_ANALYSIS.md`. | 8–9h | Bảng `pass^1`/`pass^3` kèm 95% bootstrap CI, đường cong Cost–Quality, sanity check đạt, mổ xẻ 8–10 ca lỗi thật từ `traces.jsonl`. |
| **Tuần 6** | Viết `ops_actions_server.py`, `plot_results.py`, `Dockerfile`, `README.md`. Viết Contract Test cho Repo B (kẹp passthrough proxy ~30 dòng vào `mcp_servers.yaml`). | 6–8h | Clone repo sạch → `make data && make demo` chạy ngay. Đổi command trong `mcp_servers.yaml` qua proxy passthrough → toàn bộ integration test Track B vẫn xanh. |

- **Thứ tự cắt nếu trễ:** `Dockerfile` → Track B giảm còn `retrieval_eval` + 10 câu test → bỏ `random` baseline.
- **Không bao giờ cắt:** 35 task test Track A, `pass^k`, sanity check, `FAILURE_ANALYSIS.md`, 6 lớp SQL guard, Pre-tool Guard.

---

## 8. Ràng buộc cứng (`CLAUDE.md`) & Dự phòng

- **Scope Freeze (Cấm thêm):** Web UI · FastAPI · Postgres/Redis/Elasticsearch · Langfuse · DeepEval/RAGAS · multi-turn checkpointer · fine-tune · dùng LLM chế dữ liệu đơn hàng.
- **Dự phòng chính:**
  1. Vướng API τ²-bench quá 4h ở Tuần 3 → lùi về `tau-bench` v1.
  2. Chi phí vượt trần sau pilot Tuần 3 → giảm `k` xuống 2 hoặc hạ cặp model, giữ nguyên 35 task test.
  3. `always_strong` lệch xa leaderboard → dừng debug harness trước khi publish.

---

## 9. Điểm nối với Repo B & Dòng thành tích trên CV

- **Điểm nối Repo B:** Chỉ cần sửa command trong `mcp_servers.yaml` để kẹp proxy Repo B vào giữa `mcp_client.py` và 3 server (`sql_server.py`, `rag_server.py`, `ops_actions_server.py`) — không sửa 1 dòng code lõi của Repo A. Hai bề mặt bảo vệ cho clip demo: (1) chặn thao tác ghi `submit_refund_ticket`, (2) chặn rò rỉ PII từ bảng fixture `customers_canary`.
- **Dòng CV dự kiến (100% khớp thực nghiệm):**
  > Built an MCP-based customer-ops agent with a deterministic pre-tool guard/verifier and a per-turn cascading model router. On τ²-bench retail (35 held-out tasks, k=3), adaptive routing achieved X% pass^1 / P% pass^3 at Y% of always-strong cost, outperforming a cost-matched random baseline by +D%. Validated on 100k real e-commerce orders (Olist) and Portuguese consumer law using a 6-layer read-only SQL guard and hybrid BM25+vector retrieval (Recall@5 Z%).
