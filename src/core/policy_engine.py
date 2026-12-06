"""Core LangGraph Policy Engine, LLM clients, and Track B prompt (SPEC.md §11)."""

from __future__ import annotations

import inspect
import json
import logging
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from src import config
from src.core.guard import pre_tool_guard
from src.core.router import route_turn
from src.core.verifier import (
    collect_search_policy_chunk_ids,
    extract_citations_from_text,
    verify_final_answer,
    verify_tool_result,
)
from src.schemas import (
    FinalAnswer,
    LLMCallRecord,
    LLMResponse,
    ModelTier,
    RoutingMode,
    State,
    TokenUsage,
    ToolCall,
    ToolSpec,
    TraceRecord,
    Track,
)

logger = logging.getLogger(__name__)

TRACK_B_SYSTEM_PROMPT: str = f"""You are a customer-operations assistant for a Brazilian e-commerce
platform (Olist data + Brazilian consumer law).

TEMPORAL INVARIANT:
- Current date/time ("today" / "now") is strictly AS_OF_DATE = "{config.AS_OF_DATE}".
- NEVER use SQL `'now'`, `CURRENT_DATE`, `CURRENT_TIME`, `CURRENT_TIMESTAMP`, `date()`,
  or `datetime()` without an explicit date/column argument. Use '{config.AS_OF_DATE}' whenever
  comparing against today.

DATABASE SCHEMA (SQLite `ops.db`, read-only via `run_readonly_sql`):
Tables:
- orders(order_id, customer_id, order_status, order_purchase_timestamp, order_approved_at,
  order_delivered_carrier_date, order_delivered_customer_date, order_estimated_delivery_date)
- order_items(order_id, order_item_id, product_id, seller_id, shipping_limit_date, price,
  freight_value)
- order_payments(order_id, payment_sequential, payment_type, payment_installments,
  payment_value)
- order_reviews(review_id, order_id, review_score, review_comment_title,
  review_comment_message, review_creation_date, review_answer_timestamp)
- customers(customer_id, customer_unique_id, customer_zip_code_prefix, customer_city,
  customer_state)
- sellers(seller_id, seller_zip_code_prefix, seller_city, seller_state)
- products(product_id, product_category_name, product_name_lenght,
  product_description_lenght, product_photos_qty, product_weight_g, product_length_cm,
  product_height_cm, product_width_cm)
- category_translation(product_category_name, product_category_name_english)
Views:
- v_order_delivery(order_id, customer_id, order_status, order_purchase_timestamp,
  order_delivered_customer_date, order_estimated_delivery_date, delivery_days, delay_days,
  is_late)
- v_order_value(order_id, n_items, items_total, freight_total, order_total, payment_total)

TOOL & CITATION RULES:
1. Order/customer/product/payment/delivery facts: ALWAYS query `ops.db` with
   `run_readonly_sql`. Never guess or fabricate IDs, dates, statuses, or amounts.
2. Brazilian consumer law (CDC, Decreto 7.962/2013, Decreto 6.523/2008): ALWAYS call
   `search_policy` before stating legal rights, deadlines, or obligations. Cite ONLY the exact
   `chunk_id` values returned by `search_policy` in this turn (e.g. `CDC-art49`, `D7962-art5`).
   Never invent a `chunk_id`.
3. Write actions (`cancel_*`, `modify_*`, `return_*`, `exchange_*`, `submit_refund_ticket`):
   NEVER invoke a write tool without first summarizing the exact action and parameters to the
   customer and receiving their explicit confirmation.
4. Respond clearly in the customer's language (Portuguese or English).
"""


@runtime_checkable
class LLMClient(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        model: str,
        temperature: float = config.LLM_TEMPERATURE,
    ) -> LLMResponse: ...


@runtime_checkable
class ToolExecutor(Protocol):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def resolve_model(
    tier: ModelTier,
    *,
    small_model: str | None = None,
    strong_model: str | None = None,
) -> str:
    """Resolve model identifier for `tier` (override -> config.SMALL/STRONG -> Ollama default)."""
    if tier == "small":
        return small_model or config.SMALL_MODEL or config.OLLAMA_DEV_MODEL
    if tier == "strong":
        return strong_model or config.STRONG_MODEL or config.OLLAMA_STRONG_MODEL
    raise ValueError(f"unknown model tier: {tier!r}")


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_STRAY_THINK_CLOSE_RE = re.compile(r"^.*</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_OPEN_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def _strip_think_tags(content: str | None) -> str | None:
    """Remove `<think>...</think>` blocks and any leading `...</think>` reasoning prefix."""
    if content is None:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", content)
    if "</think>" in cleaned.lower():
        cleaned = _STRAY_THINK_CLOSE_RE.sub("", cleaned)
    if "<think>" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_OPEN_RE.sub("", cleaned)
    if cleaned != content:
        cleaned = cleaned.strip()
    return cleaned


def _format_messages_for_ollama(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style chat messages into Ollama `/api/chat` message dicts."""
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        out: dict[str, Any] = {
            "role": msg.get("role", "user"),
            "content": msg.get("content") or "",
        }
        if "tool_calls" in msg and isinstance(msg["tool_calls"], list):
            ollama_tcs: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                func = tc.get("function") or {}
                raw_args = func.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {"raw": raw_args}
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                ollama_tcs.append(
                    {
                        "type": "function",
                        "function": {
                            "name": func.get("name", ""),
                            "arguments": parsed_args,
                        },
                    }
                )
            out["tool_calls"] = ollama_tcs
        if msg.get("role") == "tool" and msg.get("name"):
            out["tool_name"] = msg["name"]
        formatted.append(out)
    return formatted


class OllamaLLMClient:
    """Async Ollama `/api/chat` client implementing `LLMClient`."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float | None = None,
        client: httpx.AsyncClient | None = None,
        *,
        think: bool | None = False,
        think_by_model: dict[str, bool | None] | None = None,
    ) -> None:
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s if timeout_s is not None else config.OLLAMA_TIMEOUT_S
        self._client = client
        self.think: bool | None = think
        self.think_by_model: dict[str, bool | None] = dict(think_by_model or {})

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        model: str,
        temperature: float = config.LLM_TEMPERATURE,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": _format_messages_for_ollama(messages),
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": config.OLLAMA_NUM_CTX},
        }
        use_think = self.think_by_model.get(model, self.think)
        if use_think is not None:
            payload["think"] = use_think
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.input_schema,
                    },
                }
                for spec in tools
            ]

        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama API error {exc.response.status_code} from {self.base_url}/api/chat: "
                f"{exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Ollama connection error to {self.base_url}/api/chat: {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(
                f"Ollama returned unexpected JSON payload type: {type(data).__name__}"
            )

        msg = data.get("message") or {}
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            content = str(content)
        content = _strip_think_tags(content)

        usage = TokenUsage(
            input_tokens=int(data.get("prompt_eval_count") or 0),
            cached_input_tokens=0,
            output_tokens=int(data.get("eval_count") or 0),
        )

        parsed_tool_calls: list[ToolCall] = []
        parse_error: str | None = None
        raw_tool_calls = msg.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            parse_error = f"tool_calls must be a list, got {type(raw_tool_calls).__name__}"
        else:
            for idx, raw_tc in enumerate(raw_tool_calls):
                if not isinstance(raw_tc, dict):
                    parse_error = f"tool_call[{idx}] must be an object"
                    break
                func = raw_tc.get("function")
                if not isinstance(func, dict):
                    parse_error = f"tool_call[{idx}].function missing or invalid"
                    break
                name = func.get("name")
                if not isinstance(name, str) or not name.strip():
                    parse_error = f"tool_call[{idx}] missing function name"
                    break
                tc_id = str(raw_tc.get("id") or f"call_{uuid4().hex[:8]}_{idx}")
                raw_args = func.get("arguments")
                if raw_args is None:
                    args: dict[str, Any] = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        decoded = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        parse_error = f"invalid JSON in tool arguments for '{name}': {exc}"
                        break
                    if not isinstance(decoded, dict):
                        parse_error = (
                            f"tool arguments for '{name}' must decode to a JSON object, "
                            f"got {type(decoded).__name__}"
                        )
                        break
                    args = decoded
                else:
                    parse_error = (
                        f"tool arguments for '{name}' had unsupported type "
                        f"{type(raw_args).__name__}"
                    )
                    break
                parsed_tool_calls.append(ToolCall(id=tc_id, name=name, arguments=args))

        return LLMResponse(
            content=content,
            tool_calls=[] if parse_error else parsed_tool_calls,
            usage=usage,
            model=str(data.get("model") or model),
            latency_ms=latency_ms,
            parse_error=parse_error,
        )


def _call_with_accepted_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` passing only the keyword arguments it accepts (supports minimal test fakes)."""
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


class PolicyEngine:
    """Shared LangGraph `StateGraph(State)` engine for Track A & B (no checkpointer)."""

    def __init__(
        self,
        llm: LLMClient,
        tool_executor: ToolExecutor | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        small_model: str | None = None,
        strong_model: str | None = None,
        system_prompt: str | None = None,
        pricing: dict[str, dict[str, float]] | None = None,
        trace_path: Path | None = None,
        trace_builder: Callable[..., TraceRecord] | None = None,
        trace_writer: Callable[..., Any] | None = None,
        rng: random.Random | None = None,
        random_strong_prob: float = config.RANDOM_STRONG_PROB,
        defer_tool_execution: bool = False,
    ) -> None:
        self._llm = llm
        self._tool_executor = tool_executor
        self._tools = list(tools or [])
        self._tool_specs: dict[str, ToolSpec] = {spec.name: spec for spec in self._tools}
        self._small_model = small_model
        self._strong_model = strong_model
        self._system_prompt = system_prompt
        self._pricing = pricing
        self._trace_path = trace_path
        self._trace_builder = trace_builder
        self._trace_writer = trace_writer
        self._rng = rng
        self._random_strong_prob = random_strong_prob
        self._defer_tool_execution = defer_tool_execution
        self._graph = self._build_graph()

    def set_rng(self, rng: random.Random | None) -> None:
        """Update the RNG used by `routing_mode="random"`."""
        self._rng = rng

    def _build_graph(self) -> Any:
        graph = StateGraph(State)
        graph.add_node("router", self._node_router)
        graph.add_node("agent", self._node_agent)
        graph.add_node("pre_tool_guard", self._node_pre_tool_guard)
        graph.add_node("execute_tool", self._node_execute_tool)
        graph.add_node("post_verifier", self._node_post_verifier)
        graph.add_node("finalize", self._node_finalize)

        graph.add_conditional_edges(
            START,
            self._route_entry,
            {
                "router": "router",
                "post_verifier": "post_verifier",
            },
        )
        graph.add_edge("router", "agent")
        graph.add_conditional_edges(
            "agent",
            self._route_after_agent,
            {
                "pre_tool_guard": "pre_tool_guard",
                "post_verifier": "post_verifier",
                "finalize": "finalize",
            },
        )
        graph.add_conditional_edges(
            "pre_tool_guard",
            self._route_after_guard,
            {
                "execute_tool": "execute_tool",
                "agent": "agent",
                "finalize": "finalize",
                "end": END,
            },
        )
        graph.add_edge("execute_tool", "post_verifier")
        graph.add_conditional_edges(
            "post_verifier",
            self._route_after_verifier,
            {
                "agent": "agent",
                "finalize": "finalize",
            },
        )
        graph.add_edge("finalize", END)
        return graph.compile()

    # ------------------------------------------------------------------ nodes

    async def _node_router(self, state: State) -> dict[str, Any]:
        decision = route_turn(
            state.messages,
            state.routing_mode,
            rng=self._rng,
            random_strong_prob=self._random_strong_prob,
        )
        return {
            "route": decision,
            "tier": decision.tier,
            "started_at_ms": state.started_at_ms or time.perf_counter() * 1000.0,
        }

    async def _node_agent(self, state: State) -> dict[str, Any]:
        if len(state.llm_calls) >= state.max_llm_calls:
            return {
                "pending_tool_call": None,
                "final": FinalAnswer(
                    status="failed",
                    answer="",
                    citations=[],
                    error=f"max_llm_calls ({state.max_llm_calls}) exhausted",
                ),
            }

        model = resolve_model(
            state.tier,
            small_model=self._small_model,
            strong_model=self._strong_model,
        )
        available_tools = self._tools if state.steps < state.max_steps else None
        resp = await self._llm.complete(
            state.messages,
            available_tools,
            model=model,
            temperature=config.LLM_TEMPERATURE,
        )
        call_record = LLMCallRecord(
            model=resp.model,
            tier=state.tier,
            usage=resp.usage,
            latency_ms=resp.latency_ms,
        )
        new_llm_calls = [*state.llm_calls, call_record]

        if resp.parse_error:
            return {
                "llm_calls": new_llm_calls,
                "pending_tool_call": None,
                "parse_error": resp.parse_error,
                "final": None,
            }

        if resp.tool_calls:
            if state.steps >= state.max_steps:
                return {
                    "llm_calls": new_llm_calls,
                    "pending_tool_call": None,
                    "parse_error": None,
                    "final": FinalAnswer(
                        status="failed",
                        answer="",
                        citations=[],
                        error=f"max_steps ({state.max_steps}) exhausted",
                    ),
                }
            tc = resp.tool_calls[0]
            assistant_msg = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
            return {
                "llm_calls": new_llm_calls,
                "messages": [*state.messages, assistant_msg],
                "pending_tool_call": tc,
                "parse_error": None,
                "final": None,
            }

        answer = resp.content or ""
        citations = extract_citations_from_text(answer)
        assistant_msg = {"role": "assistant", "content": answer}
        return {
            "llm_calls": new_llm_calls,
            "messages": [*state.messages, assistant_msg],
            "pending_tool_call": None,
            "parse_error": None,
            "final": FinalAnswer(status="ok", answer=answer, citations=citations),
        }

    async def _node_pre_tool_guard(self, state: State) -> dict[str, Any]:
        tc = state.pending_tool_call
        if tc is None:
            return {
                "final": FinalAnswer(
                    status="failed",
                    error="internal error: pre_tool_guard invoked without pending_tool_call",
                )
            }

        decision = pre_tool_guard(tc, state.messages, self._tool_specs)
        if decision.status == "ok":
            return {"guard_decision": decision}

        new_blocks = [*state.guard_blocks, decision]
        tool_feedback_msg = {
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.name,
            "content": json.dumps(
                {"status": "blocked", "rule": decision.rule, "reason": decision.reason},
                ensure_ascii=False,
            ),
        }
        new_messages = [*state.messages, tool_feedback_msg]

        if len(state.llm_calls) >= state.max_llm_calls:
            return {
                "guard_decision": decision,
                "guard_blocks": new_blocks,
                "messages": new_messages,
                "pending_tool_call": None,
                "final": FinalAnswer(
                    status="failed",
                    error=f"max_llm_calls ({state.max_llm_calls}) exhausted",
                ),
            }

        if decision.rule == "unconfirmed_write":
            # Do not burn retry budget: let the agent ask the customer for explicit confirmation.
            return {
                "guard_decision": decision,
                "guard_blocks": new_blocks,
                "messages": new_messages,
                "pending_tool_call": None,
            }

        # Schema error: apply retry/escalation budget.
        updates: dict[str, Any] = {
            "guard_decision": decision,
            "guard_blocks": new_blocks,
            "messages": new_messages,
            "pending_tool_call": None,
        }
        if state.tier == "small":
            if state.retries_small < config.RETRY_SMALL:
                updates["retries_small"] = state.retries_small + 1
            elif state.routing_mode in {"adaptive", "cascade"}:
                updates["tier"] = "strong"
                updates["escalated"] = True
            else:
                updates["final"] = FinalAnswer(
                    status="failed",
                    error=f"guard blocked ({decision.rule}): {decision.reason}",
                )
        else:
            if state.retries_strong < config.RETRY_STRONG:
                updates["retries_strong"] = state.retries_strong + 1
            else:
                updates["final"] = FinalAnswer(
                    status="failed",
                    error=f"guard blocked ({decision.rule}): {decision.reason}",
                )
        return updates

    async def _node_execute_tool(self, state: State) -> dict[str, Any]:
        tc = state.pending_tool_call
        if tc is None:
            return {
                "final": FinalAnswer(
                    status="failed",
                    error="internal error: execute_tool invoked without pending_tool_call",
                )
            }
        if self._tool_executor is None:
            return {
                "final": FinalAnswer(
                    status="failed",
                    error="internal error: execute_tool invoked without tool_executor",
                )
            }

        result = await self._tool_executor.call_tool(tc.name, tc.arguments)
        tool_msg = {
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.name,
            "content": json.dumps(result, ensure_ascii=False),
        }
        return {
            "steps": state.steps + 1,
            "tool_calls": [*state.tool_calls, tc.name],
            "tool_results": [*state.tool_results, result],
            "messages": [*state.messages, tool_msg],
        }

    async def _node_post_verifier(self, state: State) -> dict[str, Any]:
        if state.pending_tool_call is not None:
            latest_tool_name = state.pending_tool_call.name
            latest_result = state.tool_results[-1]
            verdict = verify_tool_result(state, latest_tool_name, latest_result)
            new_actions = [*state.verifier_actions, verdict]
            updates: dict[str, Any] = {
                "verdict": verdict,
                "verifier_actions": new_actions,
                "pending_tool_call": None,
            }
            if verdict.action == "ok":
                return updates
            if verdict.action == "fail":
                updates["final"] = FinalAnswer(
                    status="failed",
                    error="; ".join(verdict.reasons) or "tool verification failed",
                )
                return updates

            if verdict.action == "retry":
                if state.tier == "small":
                    updates["retries_small"] = state.retries_small + 1
                else:
                    updates["retries_strong"] = state.retries_strong + 1
            elif verdict.action == "escalate":
                updates["tier"] = "strong"
                updates["escalated"] = True

            if any("empty_sql_result_for_order_id" in r for r in verdict.reasons):
                updates["messages"] = [
                    *state.messages,
                    {
                        "role": "user",
                        "name": "verifier",
                        "content": (
                            "[Verifier notice] Your SQL query filtering on order_id returned "
                            "0 rows. Verify the table/column names and order_id value and retry."
                        ),
                    },
                ]
            return updates

        candidate_answer = state.final.answer if state.final else ""
        candidate_citations = state.final.citations if state.final else []
        verdict = verify_final_answer(state, candidate_answer, candidate_citations)
        new_actions = [*state.verifier_actions, verdict]

        if verdict.action == "ok":
            return {"verdict": verdict, "verifier_actions": new_actions}

        if verdict.action == "fail":
            return {
                "verdict": verdict,
                "verifier_actions": new_actions,
                "parse_error": None,
                "final": FinalAnswer(
                    status="failed",
                    error="; ".join(verdict.reasons) or "final answer verification failed",
                ),
            }

        reasons_text = "; ".join(verdict.reasons)
        has_citation_issue = any(
            r == "missing_citations_after_search_policy" or r.startswith("hallucinated_citation:")
            for r in verdict.reasons
        )
        if has_citation_issue:
            valid_ids = sorted(collect_search_policy_chunk_ids(state))
            valid_str = ", ".join(valid_ids) if valid_ids else "(none)"
            feedback_text = (
                f"[Verifier feedback] Your previous answer was rejected ({reasons_text}). "
                f"Valid chunk_ids returned by search_policy in this turn: {valid_str}. "
                "Include the exact applicable chunk_id token(s) (e.g. CDC-art18, CDC-art49) "
                "in your answer and respond again."
            )
        else:
            feedback_text = (
                f"[Verifier feedback] Your previous attempt was rejected ({reasons_text}). "
                "Fix the issue and provide a complete response."
            )

        updates = {
            "verdict": verdict,
            "verifier_actions": new_actions,
            "parse_error": None,
            "final": None,
            "messages": [
                *state.messages,
                {
                    "role": "user",
                    "name": "verifier",
                    "content": feedback_text,
                },
            ],
        }
        if verdict.action == "retry":
            if state.tier == "small":
                updates["retries_small"] = state.retries_small + 1
            else:
                updates["retries_strong"] = state.retries_strong + 1
        elif verdict.action == "escalate":
            updates["tier"] = "strong"
            updates["escalated"] = True
        return updates

    async def _node_finalize(self, state: State) -> dict[str, Any]:
        final = state.final or FinalAnswer(
            status="failed",
            error="terminated without final answer",
        )
        finalized_state = state.model_copy(update={"final": final})
        now_ms = time.perf_counter() * 1000.0

        if self._trace_builder is not None:
            trace = _call_with_accepted_kwargs(
                self._trace_builder,
                finalized_state,
                pricing=self._pricing,
                now_ms=now_ms,
            )
        else:
            from src.telemetry import build_trace_record

            trace = build_trace_record(finalized_state, pricing=self._pricing, now_ms=now_ms)

        if self._trace_writer is not None:
            _call_with_accepted_kwargs(
                self._trace_writer,
                trace,
                path=self._trace_path,
            )
        else:
            from src.telemetry import append_trace

            append_trace(trace, path=self._trace_path)

        return {"final": final, "trace": trace}

    # ------------------------------------------------------------------ routing edges

    @staticmethod
    def _route_entry(state: State) -> str:
        if state.pending_tool_call is not None:
            return "post_verifier"
        return "router"

    @staticmethod
    def _route_after_agent(state: State) -> str:
        if state.final is not None and state.final.status == "failed":
            return "finalize"
        if state.pending_tool_call is not None:
            return "pre_tool_guard"
        return "post_verifier"

    def _route_after_guard(self, state: State) -> str:
        if state.final is not None and state.final.status == "failed":
            return "finalize"
        if state.guard_decision is not None and state.guard_decision.status == "ok":
            if self._defer_tool_execution:
                return "end"
            return "execute_tool"
        return "agent"

    @staticmethod
    def _route_after_verifier(state: State) -> str:
        if state.final is not None:
            return "finalize"
        return "agent"

    # ------------------------------------------------------------------ public API

    async def run_state(self, initial_state: State) -> State:
        """Execute a pre-constructed `State` through the PolicyEngine graph."""
        recursion_limit = max(
            50, (initial_state.max_llm_calls + initial_state.max_steps + 5) * 6
        )
        raw_result = await self._graph.ainvoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        return State.model_validate(raw_result)

    def _build_initial_state(
        self,
        messages: list[dict[str, Any]],
        *,
        track: Track,
        task_id: str,
        turn_index: int,
        trial: int,
        routing_mode: RoutingMode | None,
        max_steps: int,
        max_llm_calls: int,
    ) -> State:
        turn_messages = [dict(m) for m in messages]
        has_system = any(m.get("role") == "system" for m in turn_messages)
        if not has_system:
            prompt = self._system_prompt
            if prompt is None and track == "B":
                prompt = TRACK_B_SYSTEM_PROMPT
            if prompt:
                turn_messages.insert(0, {"role": "system", "content": prompt})

        mode = routing_mode or config.ROUTING_MODE
        return State(
            track=track,
            task_id=task_id,
            turn_index=turn_index,
            trial=trial,
            messages=turn_messages,
            routing_mode=mode,
            max_steps=max_steps,
            max_llm_calls=max_llm_calls,
            started_at_ms=time.perf_counter() * 1000.0,
        )

    async def run_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        track: Track = "B",
        task_id: str = "cli",
        turn_index: int = 0,
        trial: int = 0,
        routing_mode: RoutingMode | None = None,
        max_steps: int = config.MAX_STEPS_TRACK_B,
        max_llm_calls: int = config.MAX_LLM_CALLS_TRACK_B,
    ) -> State:
        """Execute one turn through the PolicyEngine graph and return the final `State`."""
        initial_state = self._build_initial_state(
            messages,
            track=track,
            task_id=task_id,
            turn_index=turn_index,
            trial=trial,
            routing_mode=routing_mode,
            max_steps=max_steps,
            max_llm_calls=max_llm_calls,
        )
        return await self.run_state(initial_state)

    async def start_external_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        track: Track = "A",
        task_id: str,
        turn_index: int = 0,
        trial: int = 0,
        routing_mode: RoutingMode | None = None,
        max_steps: int = config.TAU_MAX_STEPS_PER_TURN,
        max_llm_calls: int = config.TAU_MAX_LLM_CALLS_PER_TURN,
    ) -> State:
        """Start a turn with external tool execution (`SPEC.md §15`).

        Runs from `START` until either `pending_tool_call` is approved by `pre_tool_guard`
        (when `defer_tool_execution=True`) or `final` is produced and traced via `finalize`.
        """
        initial_state = self._build_initial_state(
            messages,
            track=track,
            task_id=task_id,
            turn_index=turn_index,
            trial=trial,
            routing_mode=routing_mode,
            max_steps=max_steps,
            max_llm_calls=max_llm_calls,
        )
        return await self.run_state(initial_state)

    async def resume_external_turn(
        self,
        state: State,
        tool_call: ToolCall,
        tool_result: dict[str, Any],
    ) -> State:
        """Resume a deferred turn after an external executor ran `tool_call` (`SPEC.md §15`)."""
        tool_msg = {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.name,
            "content": json.dumps(tool_result, ensure_ascii=False),
        }
        resumed_state = state.model_copy(
            update={
                "steps": state.steps + 1,
                "tool_calls": [*state.tool_calls, tool_call.name],
                "tool_results": [*state.tool_results, tool_result],
                "messages": [*state.messages, tool_msg],
                "pending_tool_call": tool_call,
                "guard_decision": None,
            }
        )
        return await self.run_state(resumed_state)
