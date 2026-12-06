# CLAUDE.md — Luật làm việc cho repo `mcp-ops-agent`

Đọc file này trước khi sửa bất kỳ thứ gì. Kế hoạch đầy đủ: [`docs/PLAN.md`](docs/PLAN.md). Interface: [`SPEC.md`](SPEC.md).

## 1. Scope freeze (PLAN §8) — CẤM thêm
Web UI · FastAPI · Postgres/Redis/Elasticsearch · Langfuse · DeepEval/RAGAS · LangGraph checkpointer (multi-turn) · fine-tune · dùng LLM để chế dữ liệu đơn hàng / đáp án SQL.
Chỉ làm đúng tuần đang được giao (hiện tại: **Tuần 3** — `PolicyEngine` deferral, `tau_agent.py`, `data/fetch_tau2.py`, `eval/splits.py`, `eval/run_tau_eval.py`, tests & pilot 5 task). Không viết trước code tuần sau (`eval/olist_golden.jsonl`, `eval/compute_gold.py`, `eval/retrieval_eval.py`, `eval/run_olist_eval.py`, `eval/judge.py`, `eval/plot_results.py`, `ops_actions_server.py`, `Dockerfile`, `docs/FAILURE_ANALYSIS.md`) và **không chạy tập 35 task test**.

## 2. Contract-first
- Contract = `SPEC.md`, `src/schemas.py`, `src/config.py`, `pyproject.toml`, `mcp_servers.yaml`. Code phải khớp contract; **đổi contract hoặc thêm/bớt dependency phải xin Coordinator trước** (post lên board, chờ duyệt).
- Tool MCP trả về đúng pydantic model trong `schemas.py`. Không thêm field tự chế (`extra="forbid"`).
- Mọi hằng số (đường dẫn, timeout, số dòng, k, model, collection) lấy từ `src.config`. Không hard-code.

## 3. No silent fallback
- Mọi lỗi lộ qua trường `status` (`ok | blocked | error | timeout | tool_unavailable | failed`) + `error` dễ đọc. Không nuốt exception, không trả kết quả rỗng giả “ok”.
- Thiếu tài nguyên (DB, index, model, kaggle.json, mạng) → lỗi rõ ràng kèm lệnh khắc phục. Không tự chuyển sang phương án khác (vd. BM25-only khi thiếu Qdrant, hay tự sửa `AS_OF_DATE`).
- Test thiếu tài nguyên → **skip có lý do** qua marker `needs_db` / `needs_index` / `network` (xử lý ở `tests/conftest.py`). Không `pass` giả, không assert lỏng cho “xanh”.

## 4. Quy tắc stdio (MCP)
- Trong `src/`: **cấm `print()`** (ruff `T20` sẽ báo). stdout của server chỉ chứa JSON-RPC.
- Log qua `logging` → `sys.stderr` (cấu hình trong `main()` của server). Cảnh báo/progress bar của thư viện phải đi stderr.
- Có test `tests/test_mcp_stdio_clean.py` kiểm tra từng dòng stdout là JSON-RPC hợp lệ.
- Script trong `data/` và tests được phép `print`.

## 5. Ownership & phối hợp swarm
- Mỗi worker chỉ sửa **file mình sở hữu** (giao trong brief). Hai worker không bao giờ sửa chung một file. Cần đổi file người khác → nhờ chủ file qua board.
- Tuần 1: Contract worker — contract files + `tests/conftest.py` + `tests/test_contract.py`. Carbon — `data/build_db.py`, `src/mcp_servers/sql_server.py`, `tests/test_sql_server.py`, `tests/test_mcp_stdio_clean.py`. Neon — `data/fetch_laws.py`, `data/laws/`, `data/SOURCES.md`, `src/mcp_servers/rag_server.py`, `tests/test_rag_server.py`.
- Tuần 2: Coordinator (`gemini-4-neon-high`) — contract Tuần 2 (`SPEC.md`, `CLAUDE.md`, `src/config.py`, `src/schemas.py`, `Makefile`, `tests/test_contract.py`). Carbon (`gemini-4-carbon-high`) — `src/mcp_client.py`, `src/telemetry.py`, `src/cli.py`, `tests/test_mcp_client.py`, `tests/test_telemetry.py`, `tests/test_cli.py`. Hydrogen (`gemini-4-hydrogen-high`) — `src/core/__init__.py`, `src/core/router.py`, `src/core/guard.py`, `src/core/verifier.py`, `src/core/policy_engine.py`, `tests/test_router.py`, `tests/test_guard.py`, `tests/test_verifier.py`, `tests/test_policy_engine.py`.
- Tuần 3: Coordinator — contract Tuần 3 (`SPEC.md`, `CLAUDE.md`, `pyproject.toml`, `.python-version`, `src/config.py`, `src/schemas.py`, `data/SOURCES.md`, `Makefile`, `tests/conftest.py`, `tests/test_contract.py`). `agent-author` (`claude-opus-5-5-high`) — `src/core/policy_engine.py`, `src/core/guard.py`, `src/telemetry.py`, `src/tau_agent.py`, `tests/test_policy_engine.py`, `tests/test_tau_agent.py`. `eval-author` (`claude-sonnet-5-5-high`) — `data/fetch_tau2.py`, `eval/__init__.py`, `eval/splits.py`, `eval/run_tau_eval.py`, `tests/test_tau_eval.py`.
- Review chéo bắt buộc (Neon ↔ Carbon); author không tự duyệt; Coordinator duyệt cuối.
- Không commit: `*.db`, `data/raw/`, `data/qdrant/`, `.fastembed_cache/`, `logs/`, `kaggle.json`, `.env`. **Có** commit: `uv.lock`, `data/laws/*.jsonl`, `data/SOURCES.md`.
- Commit message dạng Conventional Commits (`feat(sql): ...`, `test(rag): ...`, `fix(...)`). Không push remote trừ khi người dùng yêu cầu.

## 6. Lệnh (Windows: không có `make`, chạy trực tiếp)
```powershell
uv sync                                                    # cài deps (cần mạng)
uv run pytest                                              # toàn bộ test (-ra in lý do skip)
uv run pytest -m "not needs_db and not needs_index and not needs_tau2"  # chỉ test offline
uv run ruff check src tests data eval                        # lint
uv run ruff format src tests data eval                       # format
uv run python -m data.build_db                             # ops.db (cần kaggle.json)
uv run python -m data.fetch_laws                           # data/laws/*.jsonl
uv run python -m data.fetch_tau2                           # data/raw/tau2-bench (MIT)
uv run python -m src.mcp_servers.rag_server --build-index  # Qdrant index + tải model
uv run python -m src.mcp_servers.sql_server                # chạy MCP server (stdio)
uv run python -m src.cli --show-trace -q "..."             # chạy CLI Track B (Ollama)
uv run python -m eval.run_tau_eval --split pilot           # chạy pilot Track A (Ollama)
```
Biến môi trường override: `OPS_DB_PATH`, `LAWS_DIR`, `QDRANT_PATH`, `FASTEMBED_CACHE_PATH`, `TAU2_DATA_DIR`, `TAU_EVAL_DIR`, `TAU_SMALL_MODEL`, `TAU_STRONG_MODEL`, `TAU_SMALL_THINK`, `TAU_STRONG_THINK`, `TAU_USER_LLM`, `TAU_MAX_STEPS_PER_TURN`, `TAU_MAX_LLM_CALLS_PER_TURN`, `TAU_ORCHESTRATOR_MAX_STEPS`, `TAU_ORCHESTRATOR_MAX_ERRORS`, `LOG_DIR`, `LOG_LEVEL`, `ROUTING_MODE`, `RANDOM_STRONG_PROB`, `MCP_SERVERS_CONFIG`, `MCP_CALL_TIMEOUT_S`, `OLLAMA_BASE_URL`, `OLLAMA_TIMEOUT_S`, `OLLAMA_NUM_CTX`, `OLLAMA_DEV_MODEL`, `OLLAMA_STRONG_MODEL`, `SMALL_MODEL`, `STRONG_MODEL`, `RUN_NETWORK_TESTS=1`.

## 7. Bất biến dữ liệu
- `AS_OF_DATE = "2018-10-17 17:30:18"` là “hôm nay” của Track B. SQL không bao giờ dùng `'now'`/`CURRENT_*`.
- Đáp án/gold chỉ sinh từ dữ liệu thật bằng code (`compute_gold.py`), không do LLM viết.
- `mcp` SDK pin `<2` (API `FastMCP` v1).
