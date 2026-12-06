"""Unit tests for `src/telemetry.py` (`SPEC.md §12`)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src import config
from src.schemas import (
    FinalAnswer,
    GuardDecision,
    LLMCallRecord,
    RouteDecision,
    RouteFeatures,
    State,
    TokenUsage,
    VerifierVerdict,
)
from src.telemetry import append_trace, build_trace_record, compute_cost_usd, load_traces


def test_compute_cost_usd_returns_none_when_pricing_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PRICING", {})
    calls = [
        LLMCallRecord(
            model="qwen3.5:9b",
            tier="small",
            usage=TokenUsage(input_tokens=1000, cached_input_tokens=200, output_tokens=300),
            latency_ms=120.0,
        )
    ]
    assert compute_cost_usd(calls) is None
    assert compute_cost_usd([]) is None
    assert compute_cost_usd(calls, pricing={}) is None


def test_compute_cost_usd_returns_none_when_any_model_missing() -> None:
    pricing = {
        "gpt-small": {"input": 0.20, "cached_input": 0.05, "output": 0.80},
    }
    calls = [
        LLMCallRecord(
            model="gpt-small",
            tier="small",
            usage=TokenUsage(input_tokens=10_000, cached_input_tokens=0, output_tokens=1_000),
        ),
        LLMCallRecord(
            model="gpt-strong-unpriced",
            tier="strong",
            usage=TokenUsage(input_tokens=5_000, cached_input_tokens=0, output_tokens=500),
        ),
    ]
    assert compute_cost_usd(calls, pricing=pricing) is None


def test_compute_cost_usd_exact_math_and_config_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    pricing = {
        "model-small": {"input": 0.50, "cached_input": 0.10, "output": 1.50},
        "model-strong": {"input": 3.00, "cached_input": 0.30, "output": 15.00},
    }
    calls = [
        LLMCallRecord(
            model="model-small",
            tier="small",
            usage=TokenUsage(
                input_tokens=200_000,
                cached_input_tokens=100_000,
                output_tokens=50_000,
            ),
        ),
        LLMCallRecord(
            model="model-strong",
            tier="strong",
            usage=TokenUsage(
                input_tokens=100_000,
                cached_input_tokens=50_000,
                output_tokens=20_000,
            ),
        ),
    ]
    # model-small: (200k*0.50 + 100k*0.10 + 50k*1.50) / 1M = (100k + 10k + 75k)/1M = 0.185
    # model-strong: (100k*3.00 + 50k*0.30 + 20k*15.00) / 1M = (300k + 15k + 300k)/1M = 0.615
    expected = 0.185 + 0.615
    assert compute_cost_usd(calls, pricing=pricing) == pytest.approx(expected)
    assert compute_cost_usd([], pricing=pricing) == 0.0

    monkeypatch.setattr(config, "PRICING", pricing)
    assert compute_cost_usd(calls) == pytest.approx(expected)


def test_build_trace_record_aggregates_all_fields() -> None:
    features = RouteFeatures(
        has_order_id=True,
        policy_keywords=True,
        n_entities=2,
        needs_aggregation=False,
        write_intent=True,
        history_len=3,
    )
    state = State(
        track="B",
        task_id="olist-07",
        turn_index=2,
        trial=1,
        routing_mode="cascade",
        route=RouteDecision(mode="cascade", tier="small", features=features, reason="cascade_init"),
        tier="strong",
        escalated=True,
        retries_small=1,
        retries_strong=1,
        steps=2,
        llm_calls=[
            LLMCallRecord(
                model="m-small",
                tier="small",
                usage=TokenUsage(input_tokens=500, cached_input_tokens=100, output_tokens=60),
                latency_ms=80.0,
            ),
            LLMCallRecord(
                model="m-strong",
                tier="strong",
                usage=TokenUsage(input_tokens=800, cached_input_tokens=200, output_tokens=140),
                latency_ms=210.0,
            ),
        ],
        tool_calls=["run_readonly_sql", "search_policy"],
        guard_blocks=[
            GuardDecision(
                status="blocked",
                tool_name="submit_refund_ticket",
                rule="unconfirmed_write",
                reason="Ask user confirmation first",
            )
        ],
        verifier_actions=[
            VerifierVerdict(action="escalate", reasons=["sql_error"]),
            VerifierVerdict(action="ok", reasons=[]),
        ],
        final=FinalAnswer(
            status="ok",
            answer="Prazo de 7 dias conforme CDC-art49.",
            citations=["CDC-art49"],
            error=None,
        ),
        started_at_ms=1_000.0,
    )

    pricing = {
        "m-small": {"input": 1.0, "cached_input": 0.2, "output": 2.0},
        "m-strong": {"input": 5.0, "cached_input": 0.5, "output": 10.0},
    }
    rec = build_trace_record(state, pricing=pricing, now_ms=1_425.5)

    assert len(rec.trace_id) == 32
    int(rec.trace_id, 16)  # valid hex uuid4
    parsed_ts = datetime.fromisoformat(rec.timestamp)
    assert parsed_ts.tzinfo == UTC

    assert rec.track == "B"
    assert rec.task_id == "olist-07"
    assert rec.turn_index == 2
    assert rec.trial == 1
    assert rec.routing_mode == "cascade"
    assert rec.route_features == features
    assert rec.initial_tier == "small"
    assert rec.escalated is True
    assert rec.retries == 2
    assert rec.steps == 2
    assert rec.tool_calls == ["run_readonly_sql", "search_policy"]
    assert len(rec.guard_blocks) == 1
    assert rec.guard_blocks[0].rule == "unconfirmed_write"
    assert [v.action for v in rec.verifier_actions] == ["escalate", "ok"]
    assert rec.input_tokens == 1300
    assert rec.cached_input_tokens == 300
    assert rec.output_tokens == 200
    expected_cost = (500 * 1.0 + 100 * 0.2 + 60 * 2.0 + 800 * 5.0 + 200 * 0.5 + 140 * 10.0) / 1e6
    assert rec.cost_usd == pytest.approx(expected_cost)
    assert rec.latency_ms == pytest.approx(425.5)
    assert rec.status == "ok"
    assert rec.error is None


def test_build_trace_record_defaults_when_route_and_final_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "PRICING", {})
    state = State(
        track="A",
        task_id="tau-12",
        routing_mode="always_strong",
        tier="strong",
        started_at_ms=5_000.0,
    )
    rec = build_trace_record(state, now_ms=4_900.0)  # negative delta clamped to 0.0
    assert rec.route_features == RouteFeatures()
    assert rec.initial_tier == "strong"
    assert rec.latency_ms == 0.0
    assert rec.cost_usd is None
    assert rec.status == "failed"
    assert rec.error == "no_final_answer"


def test_append_and_load_traces_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_file = tmp_path / "nested" / "traces.jsonl"
    monkeypatch.setattr(config, "TRACES_PATH", trace_file)

    assert load_traces() == []

    state1 = State(
        track="B",
        task_id="q1",
        turn_index=0,
        routing_mode="adaptive",
        final=FinalAnswer(status="ok", answer="Resposta 1"),
        started_at_ms=100.0,
    )
    state2 = State(
        track="B",
        task_id="q1",
        turn_index=1,
        routing_mode="adaptive",
        final=FinalAnswer(status="failed", answer="", error="max_steps_exceeded"),
        started_at_ms=200.0,
    )
    r1 = build_trace_record(state1, now_ms=150.0)
    r2 = build_trace_record(state2, now_ms=290.0)

    written_path = append_trace(r1)
    assert written_path == trace_file
    append_trace(r2, path=trace_file)

    raw_lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2

    loaded = load_traces()
    assert loaded == [r1, r2]

    # Corrupt line must fail loudly (no silent skip)
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write('{"invalid_schema": true}\n')
    with pytest.raises(ValidationError):
        load_traces(trace_file)
