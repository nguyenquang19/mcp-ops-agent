"""Project-wide constants and environment overrides.

Rules (see CLAUDE.md):
- Constants + env overrides only. No business logic, no I/O beyond reading env.
- Relative paths from env are resolved against PROJECT_ROOT, so servers behave the
  same regardless of the process working directory.
- Invalid env values raise at import time (no silent fallback).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import get_args

from src.schemas import RoutingMode

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _path_env(name: str, default: str) -> Path:
    """Read a path from env `name` (default `default`), relative to PROJECT_ROOT."""
    raw = os.environ.get(name) or default
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


# --------------------------------------------------------------------------- paths
DATA_DIR: Path = PROJECT_ROOT / "data"
DB_PATH: Path = _path_env("OPS_DB_PATH", "data/ops.db")
LAWS_DIR: Path = _path_env("LAWS_DIR", "data/laws")
QDRANT_PATH: Path = _path_env("QDRANT_PATH", "data/qdrant")
EMBED_CACHE_DIR: Path = _path_env("FASTEMBED_CACHE_PATH", ".fastembed_cache")
RAW_DIR: Path = DATA_DIR / "raw"  # downloads (Kaggle CSV, raw law HTML); gitignored
LOG_DIR: Path = _path_env("LOG_DIR", "logs")
TRACES_PATH: Path = LOG_DIR / "traces.jsonl"
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()

# --------------------------------------------------------------------------- Track B data
# max(orders.order_purchase_timestamp) in Olist. data/build_db.py asserts equality and
# fails loudly on mismatch. Every "today" in Track B means this instant.
AS_OF_DATE: str = "2018-10-17 17:30:18"

# --------------------------------------------------------------------------- SQL guard
SQL_TIMEOUT_S: float = 3.0  # layer 5: wall-clock budget per query (progress handler)
SQL_MAX_ROWS: int = 50  # layer 6: rows returned; truncated=True if more exist

# --------------------------------------------------------------------------- RAG
LAW_SOURCES: dict[str, dict[str, str]] = {
    "CDC": {
        "name": "Lei nº 8.078, de 11 de setembro de 1990 (Código de Defesa do Consumidor)",
        "url": "https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm",
        "file": "cdc.jsonl",
    },
    "D7962": {
        "name": "Decreto nº 7.962, de 15 de março de 2013 (comércio eletrônico)",
        "url": "https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2013/decreto/d7962.htm",
        "file": "d7962.jsonl",
    },
    "D6523": {
        "name": "Decreto nº 6.523, de 31 de julho de 2008 (SAC)",
        "url": "https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/decreto/d6523.htm",
        "file": "d6523.jsonl",
    },
}
LAW_CODES: tuple[str, ...] = tuple(LAW_SOURCES)
REQUIRED_CDC_ARTICLES: tuple[str, ...] = (*(str(n) for n in range(18, 27)), "35", "49")

EMBED_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QDRANT_COLLECTION: str = "br_consumer_law"
BM25_LANGUAGE: str = "portuguese"  # snowballstemmer algorithm name
RRF_K: int = 60
RAG_TOP_K_DEFAULT: int = 5
RAG_TOP_K_MAX: int = 20
RAG_CANDIDATES: int = 20  # per-retriever candidate pool fed into RRF

# --------------------------------------------------------------------------- Week 2+
# Values below are declared so the contract is stable.


def _routing_mode_env() -> RoutingMode:
    raw = os.environ.get("ROUTING_MODE", "adaptive")
    if raw not in get_args(RoutingMode):
        raise ValueError(f"ROUTING_MODE={raw!r} invalid; expected one of {get_args(RoutingMode)}")
    return raw  # type: ignore[return-value]


def _probability_env(name: str, default: str) -> float:
    raw = os.environ.get(name, default)
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} must be a float in [0.0, 1.0]") from exc
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"{name}={val!r} must be in [0.0, 1.0]")
    return val


def _positive_int_env(name: str, default: str) -> int:
    raw = os.environ.get(name, default)
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} must be a positive integer") from exc
    if val <= 0:
        raise ValueError(f"{name}={val!r} must be > 0")
    return val


def _bool_env(name: str, default: str) -> bool:
    raw = (os.environ.get(name) or default).strip().lower()
    if raw in {"true", "1", "yes"}:
        return True
    if raw in {"false", "0", "no"}:
        return False
    raise ValueError(f"{name}={raw!r} must be a boolean (true/false/1/0/yes/no)")


ROUTING_MODE: RoutingMode = _routing_mode_env()  # placeholder; winner chosen on dev in Week 4

MCP_SERVERS_CONFIG: Path = _path_env("MCP_SERVERS_CONFIG", "mcp_servers.yaml")
MCP_CALL_TIMEOUT_S: float = float(os.environ.get("MCP_CALL_TIMEOUT_S", "30.0"))

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_TIMEOUT_S: float = float(os.environ.get("OLLAMA_TIMEOUT_S", "180.0"))
# 8192 lets qwen3:4b-instruct (3.9 GB) + qwen3:14b (10.0 GB) co-reside in 16 GB VRAM.
OLLAMA_NUM_CTX: int = _positive_int_env("OLLAMA_NUM_CTX", "8192")
OLLAMA_DEV_MODEL: str = os.environ.get("OLLAMA_DEV_MODEL", "qwen3.5:9b")  # local dev model (Week 2)
OLLAMA_STRONG_MODEL: str = os.environ.get("OLLAMA_STRONG_MODEL", OLLAMA_DEV_MODEL)
SMALL_MODEL: str | None = (
    os.environ.get("SMALL_MODEL") or None
)  # API pair chosen after Week-3 pilot
STRONG_MODEL: str | None = (
    os.environ.get("STRONG_MODEL") or None
)  # API pair chosen after Week-3 pilot
LLM_TEMPERATURE: float = 0.0
RANDOM_STRONG_PROB: float = _probability_env("RANDOM_STRONG_PROB", "0.5")

RETRY_SMALL: int = 1  # retries on the small model within one turn
RETRY_STRONG: int = 1  # retries on the strong model after escalation
MAX_STEPS_TRACK_B: int = 6  # tool calls per question (Track A uses tau2's own limit)
MAX_LLM_CALLS_TRACK_B: int = 8  # LLM calls per question

# USD per 1M tokens, keyed by model id:
#   {"<model>": {"input": float, "cached_input": float, "output": float}}
# Placeholder: filled and dated after the Week-3 pilot (chốt sau pilot Tuần 3).
PRICING: dict[str, dict[str, float]] = {}
PRICING_DATE: str | None = None  # ISO date the prices were looked up

# Tool names starting with any of these are write actions: pre_tool_guard requires an
# explicit customer confirmation before they run. "submit_refund_ticket" is a full name
# (Week-6 ops_actions_server) matched as a prefix.
WRITE_TOOL_PREFIXES: tuple[str, ...] = (
    "cancel_",
    "modify_",
    "return_",
    "exchange_",
    "submit_refund_ticket",
)

# --------------------------------------------------------------------------- Week 3: Track A
TAU2_BENCH_REPO: str = "https://github.com/sierra-research/tau2-bench.git"
TAU2_BENCH_COMMIT: str = "65e418bb7cea9cbf546811ac9ec96e7f4468e6c4"
TAU2_DATA_DIR: Path = _path_env("TAU2_DATA_DIR", "data/raw/tau2-bench/data")
TAU_DOMAIN: str = "retail"
TAU_TASK_SPLIT: str = "base"

TAU_SMALL_MODEL: str = os.environ.get("TAU_SMALL_MODEL", "qwen3:4b-instruct")
TAU_STRONG_MODEL: str = os.environ.get("TAU_STRONG_MODEL", "qwen3:14b")
TAU_SMALL_THINK: bool = _bool_env("TAU_SMALL_THINK", "false")
TAU_STRONG_THINK: bool = _bool_env("TAU_STRONG_THINK", "true")
TAU_USER_LLM: str = os.environ.get("TAU_USER_LLM", "ollama_chat/qwen3:14b")

TAU_MAX_STEPS_PER_TURN: int = _positive_int_env("TAU_MAX_STEPS_PER_TURN", "12")
TAU_MAX_LLM_CALLS_PER_TURN: int = _positive_int_env("TAU_MAX_LLM_CALLS_PER_TURN", "16")
TAU_ORCHESTRATOR_MAX_STEPS: int = _positive_int_env("TAU_ORCHESTRATOR_MAX_STEPS", "60")
TAU_ORCHESTRATOR_MAX_ERRORS: int = _positive_int_env("TAU_ORCHESTRATOR_MAX_ERRORS", "10")

TAU_TOTAL_TASKS: int = 50
TAU_DEV_SIZE: int = 15
TAU_TEST_SIZE: int = 35
TAU_PILOT_SIZE: int = 5
TAU_SPLIT_SEED: int = 42
TAU_EVAL_DIR: Path = _path_env("TAU_EVAL_DIR", "logs/tau_eval")
