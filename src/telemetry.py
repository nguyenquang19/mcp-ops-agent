"""JSONL turn-level trace telemetry and USD cost accounting (`SPEC.md §12`).

Rules (see CLAUDE.md):
- Never silently return `0.0` for `cost_usd` when `config.PRICING` is unset/empty or
  missing any called model; return `None`.
- Strictly no `print()` in `src/` (stdout is reserved for MCP JSON-RPC).
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from src import config
from src.schemas import LLMCallRecord, RouteFeatures, State, TraceRecord

TOKENS_PER_MILLION: float = 1_000_000.0

# Serializes JSONL appends across threads (tau2 runs simulations in worker threads).
_APPEND_LOCK = threading.Lock()


def compute_cost_usd(
    llm_calls: list[LLMCallRecord],
    pricing: dict[str, dict[str, float]] | None = None,
) -> float | None:
    """Compute total USD cost across `llm_calls`, or `None` if pricing is incomplete.

    Uses `config.PRICING` when `pricing is None`. Returns `None` when the pricing table
    is empty or any model referenced in `llm_calls` is absent from `pricing`.
    """
    effective_pricing = config.PRICING if pricing is None else pricing
    if not effective_pricing:
        return None

    total_usd = 0.0
    for call in llm_calls:
        model_rates = effective_pricing.get(call.model)
        if model_rates is None:
            return None
        usage = call.usage
        call_usd = (
            usage.input_tokens * model_rates["input"]
            + usage.cached_input_tokens * model_rates["cached_input"]
            + usage.output_tokens * model_rates["output"]
        ) / TOKENS_PER_MILLION
        total_usd += call_usd

    return total_usd


def build_trace_record(
    state: State,
    *,
    pricing: dict[str, dict[str, float]] | None = None,
    now_ms: float | None = None,
) -> TraceRecord:
    """Aggregate one completed turn `State` into an immutable `TraceRecord`."""
    end_ms = time.monotonic() * 1000.0 if now_ms is None else now_ms
    latency_ms = max(0.0, end_ms - state.started_at_ms)

    route_features = (
        state.route.features.model_copy(deep=True) if state.route is not None else RouteFeatures()
    )
    initial_tier = state.route.tier if state.route is not None else state.tier

    input_tokens = sum(c.usage.input_tokens for c in state.llm_calls)
    cached_input_tokens = sum(c.usage.cached_input_tokens for c in state.llm_calls)
    output_tokens = sum(c.usage.output_tokens for c in state.llm_calls)
    cost_usd = compute_cost_usd(state.llm_calls, pricing=pricing)

    status = state.final.status if state.final is not None else "failed"
    error = state.final.error if state.final is not None else "no_final_answer"

    return TraceRecord(
        trace_id=uuid4().hex,
        timestamp=datetime.now(UTC).isoformat(),
        track=state.track,
        task_id=state.task_id,
        turn_index=state.turn_index,
        trial=state.trial,
        routing_mode=state.routing_mode,
        route_features=route_features,
        initial_tier=initial_tier,
        escalated=state.escalated,
        retries=state.retries_small + state.retries_strong,
        steps=state.steps,
        llm_calls=[c.model_copy(deep=True) for c in state.llm_calls],
        tool_calls=list(state.tool_calls),
        guard_blocks=[g.model_copy(deep=True) for g in state.guard_blocks],
        verifier_actions=[v.model_copy(deep=True) for v in state.verifier_actions],
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        status=status,
        error=error,
    )


def append_trace(record: TraceRecord, path: Path | None = None) -> Path:
    """Append one `TraceRecord` as a single UTF-8 JSONL line and return the target path."""
    target = config.TRACES_PATH if path is None else Path(path)
    line = record.model_dump_json() + "\n"
    with _APPEND_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return target


def load_traces(path: Path | None = None) -> list[TraceRecord]:
    """Load and validate all `TraceRecord` lines from `path` (or `config.TRACES_PATH`)."""
    target = config.TRACES_PATH if path is None else Path(path)
    if not target.exists():
        return []
    records: list[TraceRecord] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(TraceRecord.model_validate_json(stripped))
    return records
