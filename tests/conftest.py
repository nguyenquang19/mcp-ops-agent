"""Shared pytest plumbing (minimal). Module-specific fixtures live in each test file.

Markers (declared in pyproject.toml) are turned into explicit skips with a reason when
the resource is missing -- never a silent pass:
- needs_db     -> config.DB_PATH must exist.
- needs_index  -> config.QDRANT_PATH and config.EMBED_CACHE_DIR must exist and be non-empty.
- needs_tau2   -> config.TAU2_DATA_DIR retail domain files must exist.
- network      -> only runs when RUN_NETWORK_TESTS=1.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src import config as cfg

# Must run before any test imports `tau2` / `litellm`, which bind DATA_DIR at import time.
os.environ.setdefault("TAU2_DATA_DIR", str(cfg.TAU2_DATA_DIR))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _non_empty_dir(p: Path) -> bool:
    return p.is_dir() and any(p.iterdir())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    db_ok = cfg.DB_PATH.is_file()
    index_ok = _non_empty_dir(cfg.QDRANT_PATH) and _non_empty_dir(cfg.EMBED_CACHE_DIR)
    tau2_retail_dir = cfg.TAU2_DATA_DIR / "tau2" / "domains" / "retail"
    tau2_ok = (tau2_retail_dir / "tasks.json").is_file() and (tau2_retail_dir / "db.json").is_file()
    net_ok = os.environ.get("RUN_NETWORK_TESTS") == "1"

    skip_db = pytest.mark.skip(
        reason=f"needs_db: {cfg.DB_PATH} not found -- build it with "
        "`uv run python -m data.build_db` (requires kaggle.json)"
    )
    skip_index = pytest.mark.skip(
        reason=f"needs_index: Qdrant index ({cfg.QDRANT_PATH}) or fastembed cache "
        f"({cfg.EMBED_CACHE_DIR}) missing -- run "
        "`uv run python -m src.mcp_servers.rag_server --build-index`"
    )
    skip_tau2 = pytest.mark.skip(
        reason=f"needs_tau2: tau2 retail data missing under {cfg.TAU2_DATA_DIR} -- run "
        "`uv run python -m data.fetch_tau2`"
    )
    skip_net = pytest.mark.skip(reason="network: set RUN_NETWORK_TESTS=1 to run")

    for item in items:
        if "needs_db" in item.keywords and not db_ok:
            item.add_marker(skip_db)
        if "needs_index" in item.keywords and not index_ok:
            item.add_marker(skip_index)
        if "needs_tau2" in item.keywords and not tau2_ok:
            item.add_marker(skip_tau2)
        if "network" in item.keywords and not net_ok:
            item.add_marker(skip_net)
