# Windows note: `make` is not installed on the dev machine. Every target is a single
# `uv run ...` command -- copy it into PowerShell directly (see CLAUDE.md / SPEC.md).

.PHONY: sync data db laws tau2-data index test lint format pilot-a eval-a eval-b demo

sync:
	uv sync

data: db laws

db:
	uv run python -m data.build_db

laws:
	uv run python -m data.fetch_laws

tau2-data:
	uv run python -m data.fetch_tau2

index:
	uv run python -m src.mcp_servers.rag_server --build-index

test:
	uv run pytest

lint:
	uv run ruff check src tests data eval

format:
	uv run ruff format src tests data eval

pilot-a:
	uv run python -m eval.run_tau_eval --split pilot --modes always_small,always_strong,adaptive --num-trials 1 --max-concurrency 1

eval-a:
	uv run python -m eval.run_tau_eval --split dev --modes always_small,always_strong,adaptive,cascade,random --num-trials 1 --max-concurrency 1

eval-b:
	@echo "Tuần 4-5: eval/run_olist_eval.py (not implemented yet)"

demo:
	uv run python -m src.cli
