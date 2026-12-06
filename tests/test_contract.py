"""Contract smoke tests for src/config.py and src/schemas.py (owned by the contract worker)."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from src import config
from src.schemas import LawChunk, LLMResponse, SqlResult, State, TokenUsage, ToolSpec


def test_as_of_date_format() -> None:
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", config.AS_OF_DATE)


def test_paths_are_absolute() -> None:
    for p in (config.DB_PATH, config.LAWS_DIR, config.QDRANT_PATH, config.TRACES_PATH):
        assert p.is_absolute()


@pytest.mark.parametrize("cid", ["CDC-art49", "CDC-art54-A", "D7962-art5", "D6523-art4"])
def test_chunk_id_valid(cid: str) -> None:
    law, art = cid.split("-art")
    LawChunk(chunk_id=cid, law=law, article=art, text="Art. x", source_url="https://x")


@pytest.mark.parametrize("cid", ["cdc-art49", "CDC-49", "CDC-art49a", "LEI-art1", "CDC-art"])
def test_chunk_id_invalid(cid: str) -> None:
    with pytest.raises(ValidationError):
        LawChunk(chunk_id=cid, law="CDC", article="49", text="Art. 49", source_url="https://x")


def test_sql_result_rejects_unknown_status_and_fields() -> None:
    with pytest.raises(ValidationError):
        SqlResult(status="weird")
    with pytest.raises(ValidationError):
        SqlResult(status="ok", extra_field=1)


def test_week2_config_constants_and_defaults() -> None:
    assert config.MCP_SERVERS_CONFIG.is_absolute()
    assert config.MCP_CALL_TIMEOUT_S > 0
    assert config.OLLAMA_BASE_URL.startswith("http")
    assert config.OLLAMA_TIMEOUT_S > 0
    assert config.OLLAMA_DEV_MODEL == "qwen3.5:9b" or bool(config.OLLAMA_DEV_MODEL)
    assert config.LLM_TEMPERATURE == 0.0
    assert 0.0 <= config.RANDOM_STRONG_PROB <= 1.0


def test_week2_schemas_forbid_extra_fields() -> None:
    spec = ToolSpec(name="run_readonly_sql", description="Run SQL", input_schema={"type": "object"})
    assert spec.name == "run_readonly_sql"
    resp = LLMResponse(model="qwen3.5:9b", usage=TokenUsage(input_tokens=10, output_tokens=5))
    assert resp.usage.input_tokens == 10
    state = State(track="B", task_id="t1", routing_mode="adaptive")
    assert state.max_steps == 6
    assert state.max_llm_calls == 8
    assert state.tool_calls == []
    with pytest.raises(ValidationError):
        ToolSpec(name="x", unknown=1)
    with pytest.raises(ValidationError):
        LLMResponse(model="x", unknown=1)
