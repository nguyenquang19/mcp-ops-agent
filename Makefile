# Windows note: `make` is not installed on the dev machine. Every target is a single
# `uv run ...` command -- copy it into PowerShell directly (see CLAUDE.md / SPEC.md).

.PHONY: sync data db laws index test lint format eval-a eval-b demo

sync:
	uv sync

data: db laws

db:
	uv run python -m data.build_db

laws:
	uv run python -m data.fetch_laws

index:
	uv run python -m src.mcp_servers.rag_server --build-index

test:
	uv run pytest

lint:
	uv run ruff check src tests data

format:
	uv run ruff format src tests data

eval-a:
	@echo "Tuần 4-5: eval/run_tau_eval.py (not implemented yet)"

eval-b:
	@echo "Tuần 4-5: eval/run_olist_eval.py (not implemented yet)"

demo:
	@echo "Tuần 2/6: src/cli.py demo (not implemented yet)"
