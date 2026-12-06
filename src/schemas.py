"""Pydantic v2 contract shared by every module.

Week 1 (implemented by MCP servers): SqlResult, SchemaInfo, AsOfDate, LawChunk,
PolicyHit, SearchPolicyResult.
Week 2+ (shape only, no logic yet): RouteFeatures, RouteDecision, ToolCall,
GuardDecision, VerifierVerdict, FinalAnswer, TokenUsage, LLMCallRecord, TraceRecord, State.

Changing anything here is a contract change: ask the Coordinator first (CLAUDE.md).
This module must not import from other src modules (src.config imports from here).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# =============================================================================== shared literals

ToolStatus = Literal["ok", "blocked", "error", "timeout", "tool_unavailable", "failed"]
"""
ok               -- call succeeded (an empty result is still ok).
blocked          -- a deterministic guard refused the request before/while executing.
error            -- request was allowed but failed (SQL error, bad argument, missing resource).
timeout          -- execution budget exceeded (SQL_TIMEOUT_S).
tool_unavailable -- MCP server unreachable after 1 reconnect (set by mcp_client, Week 2).
failed           -- turn/task budget exhausted (set by policy engine, Week 2).
"""

SqlGuardLayer = Literal["parse", "realtime", "readonly", "authorizer", "timeout"]
"""Which SQL guard layer stopped the query (SPEC.md §2.3). Layer 6 (row cap) never blocks."""

LawCode = Literal["CDC", "D7962", "D6523"]
RoutingMode = Literal["always_small", "always_strong", "random", "adaptive", "cascade"]
ModelTier = Literal["small", "strong"]
Track = Literal["A", "B"]
TauSplit = Literal["pilot", "dev", "test"]

CHUNK_ID_PATTERN = r"^(CDC|D7962|D6523)-art[0-9]+(-[A-Z])?$"
"""e.g. CDC-art49, CDC-art54-A, D7962-art5, D6523-art4."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =============================================================================== Week 1: SQL tools


class ColumnInfo(_Model):
    name: str
    type: str = Field(description="Declared SQLite type ('TEXT', 'INTEGER', 'REAL'; '' for views)")
    notnull: bool = False
    pk: bool = False


class SchemaInfo(_Model):
    """Output of sql_server.get_schema()."""

    status: ToolStatus
    tables: dict[str, list[ColumnInfo]] = Field(default_factory=dict)
    views: dict[str, list[ColumnInfo]] = Field(default_factory=dict)
    error: str | None = None


class SqlResult(_Model):
    """Output of sql_server.run_readonly_sql(query)."""

    status: ToolStatus
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(
        default_factory=list, description="JSON scalars only: int | float | str | None"
    )
    row_count: int = Field(0, description="len(rows); never more than SQL_MAX_ROWS")
    truncated: bool = Field(False, description="True iff the query had more than SQL_MAX_ROWS rows")
    error: str | None = None
    guard_layer: SqlGuardLayer | None = Field(
        None, description="Set iff status is 'blocked' or 'timeout'"
    )


class AsOfDate(_Model):
    """Output of sql_server.get_as_of_date()."""

    status: ToolStatus
    as_of_date: str | None = Field(None, description="'YYYY-MM-DD HH:MM:SS' (config.AS_OF_DATE)")
    error: str | None = None


# =============================================================================== Week 1: RAG


class LawChunk(_Model):
    """One line of data/laws/*.jsonl = one article (Art.) of one law."""

    chunk_id: str = Field(pattern=CHUNK_ID_PATTERN)
    law: LawCode
    article: str = Field(pattern=r"^[0-9]+(-[A-Z])?$", description="'49', '54-A'")
    title: str | None = Field(None, description="Nearest enclosing heading (Seção/Capítulo)")
    text: str = Field(min_length=1, description="Full current article text, starts with 'Art. '")
    source_url: str


class PolicyHit(_Model):
    chunk_id: str = Field(pattern=CHUNK_ID_PATTERN)
    law: LawCode
    article: str
    text: str
    score: float = Field(description="RRF score: sum over retrievers of 1/(RRF_K + rank)")


class SearchPolicyResult(_Model):
    """Output of rag_server.search_policy(query, top_k)."""

    status: ToolStatus
    hits: list[PolicyHit] = Field(default_factory=list)
    error: str | None = None


# ====================================================================== Week 2+: Core Policy Engine


class ToolSpec(_Model):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class RouteFeatures(_Model):
    has_order_id: bool = False
    policy_keywords: bool = False
    n_entities: int = 0
    needs_aggregation: bool = False  # tổng hợp / so sánh
    write_intent: bool = False  # cancel / exchange / return / refund
    history_len: int = 0  # number of prior messages in the conversation


class RouteDecision(_Model):
    mode: RoutingMode
    tier: ModelTier
    features: RouteFeatures
    reason: str | None = None


class ToolCall(_Model):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class GuardDecision(_Model):
    """pre_tool_guard verdict (deterministic, 0 tokens)."""

    status: Literal["ok", "blocked"]
    tool_name: str
    rule: Literal["schema", "unconfirmed_write"] | None = None  # set iff blocked
    reason: str | None = None  # internal feedback returned to the agent when blocked


class VerifierVerdict(_Model):
    """post_verifier verdict (deterministic, 0 tokens)."""

    action: Literal["ok", "retry", "escalate", "fail"]
    reasons: list[str] = Field(default_factory=list)


class FinalAnswer(_Model):
    status: Literal["ok", "failed"]
    answer: str = ""
    citations: list[str] = Field(
        default_factory=list, description="chunk_ids returned by search_policy in this turn"
    )
    error: str | None = None


class TokenUsage(_Model):
    input_tokens: int = 0  # non-cached input
    cached_input_tokens: int = 0
    output_tokens: int = 0


class LLMResponse(_Model):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    latency_ms: float = 0.0
    parse_error: str | None = None


class LLMCallRecord(_Model):
    model: str
    tier: ModelTier
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0


class TraceRecord(_Model):
    """One JSONL line in logs/traces.jsonl, written by finalize (one per turn)."""

    trace_id: str
    timestamp: str  # ISO-8601 UTC
    track: Track
    task_id: str
    turn_index: int = 0
    trial: int = 0  # tau2 --num-trials index (Track A)
    routing_mode: RoutingMode
    route_features: RouteFeatures
    initial_tier: ModelTier
    escalated: bool = False
    retries: int = 0
    steps: int = 0  # tool calls executed
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)  # tool names, in order
    guard_blocks: list[GuardDecision] = Field(default_factory=list)
    verifier_actions: list[VerifierVerdict] = Field(default_factory=list)
    input_tokens: int = 0  # totals over llm_calls
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # None while config.PRICING is unset
    latency_ms: float = 0.0  # excludes MCP server start-up time
    status: Literal["ok", "failed"]
    error: str | None = None


class State(_Model):
    """LangGraph StateGraph state for one turn (messages passed explicitly, no checkpointer)."""

    track: Track
    task_id: str
    turn_index: int = 0
    trial: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list)  # OpenAI-style chat messages
    routing_mode: RoutingMode
    route: RouteDecision | None = None
    tier: ModelTier = "small"
    escalated: bool = False
    retries_small: int = 0
    retries_strong: int = 0
    steps: int = 0
    max_steps: int = 6
    max_llm_calls: int = 8
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)
    pending_tool_call: ToolCall | None = None
    tool_results: list[dict[str, Any]] = Field(
        default_factory=list, description="Raw tool outputs of the current turn (for verifier)"
    )
    guard_decision: GuardDecision | None = None
    guard_blocks: list[GuardDecision] = Field(default_factory=list)
    verdict: VerifierVerdict | None = None
    verifier_actions: list[VerifierVerdict] = Field(default_factory=list)
    parse_error: str | None = None
    final: FinalAnswer | None = None
    trace: TraceRecord | None = None
    started_at_ms: float = 0.0


# ====================================================================== Week 3: Track A Evaluation


class TauTaskRunRecord(_Model):
    """One completed (task_id, routing_mode, trial) line in `<split>_runs.jsonl`."""

    task_id: str
    split: TauSplit
    routing_mode: RoutingMode
    trial: int
    reward: float
    db_match: bool | None = None
    termination_reason: str
    n_turns: int = 0
    n_llm_calls: int = 0
    n_strong_calls: int = 0
    n_escalations: int = 0
    n_tool_calls: int = 0
    n_guard_blocks: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    wall_time_s: float = 0.0
    p50_turn_latency_ms: float = 0.0
    p95_turn_latency_ms: float = 0.0
    status: Literal["ok", "error"]
    error: str | None = None
    timestamp: str


class TauModeSummary(_Model):
    """Aggregated Track A evaluation summary for one routing mode."""

    routing_mode: RoutingMode
    split: TauSplit
    num_tasks: int
    num_trials: int
    pass_at_1: float
    pass_at_k: float
    db_match_rate: float
    mean_tokens_per_task: float
    strong_call_ratio: float
    escalation_rate: float
    guard_block_rate: float
    mean_wall_time_s: float
    p50_turn_latency_ms: float
    p95_turn_latency_ms: float
    error_count: int
