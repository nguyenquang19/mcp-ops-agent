"""Track A `tau2-bench` adapter wrapping our shared `PolicyEngine` (`SPEC.md §16`).

Rules (see CLAUDE.md):
- Configure `TAU2_DATA_DIR` and `LITELLM_LOCAL_MODEL_COST_MAP` before importing `tau2`.
- Strictly no `print()` in `src/` (stdout is reserved for MCP JSON-RPC).
- Never emit an `AssistantMessage` with both text `content` and `tool_calls`, or with neither.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from src import config

# Must be set before importing `tau2` (which reads TAU2_DATA_DIR and imports litellm).
os.environ.setdefault("TAU2_DATA_DIR", str(config.TAU2_DATA_DIR))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from tau2.agent.base_agent import (  # noqa: E402
    HalfDuplexAgent,
    ValidAgentInputMessage,
    is_valid_agent_history_message,
)
from tau2.data_model.message import (  # noqa: E402
    APICompatibleMessage,
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.message import ToolCall as TauToolCall  # noqa: E402
from tau2.environment.tool import Tool  # noqa: E402
from tau2.registry import registry  # noqa: E402

from src.core.policy_engine import (  # noqa: E402
    LLMClient,
    OllamaLLMClient,
    PolicyEngine,
    _strip_think_tags,
)
from src.schemas import RoutingMode, State, ToolCall, ToolSpec  # noqa: E402

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_TAU_AGENT_NAME: str = "mcp_ops_policy_agent"

FALLBACK_ERROR_MESSAGE: str = (
    "I apologize, but I encountered an issue processing your request. "
    "Could you please clarify or try again?"
)

TRACK_A_AGENT_INSTRUCTION: str = """You are a customer service agent helping the user strictly \
according to the <policy> below.

RULES:
1. In each turn, either make a tool call OR send a message to the user — never both at the same \
time.
2. Always look up customer, order, and product details with read tools before answering or acting. \
Never guess or fabricate IDs, prices, items, or statuses. NEVER invent or guess placeholder \
values (e.g., 'user@example.com', 'John Doe', '12345', or fake order IDs); if the customer has \
not provided their email, full name + zip code, or order ID, ask the customer directly before \
calling any lookup tool.
3. Before calling any write/modifying tool (`cancel_*`, `modify_*`, `return_*`, `exchange_*`), you \
MUST first summarize the exact action and all relevant details (order ID, items, address/payment \
changes, reason) and ask the customer for explicit yes/no confirmation. Only invoke the write tool \
after the customer explicitly confirms.
4. Respond clearly, accurately, and concisely in English. Always generate valid JSON for tool \
arguments."""


def build_tau_system_prompt(domain_policy: str) -> str:
    """Combine Track A rules with the `tau2` domain policy."""
    return (
        f"<instructions>\n{TRACK_A_AGENT_INSTRUCTION}\n</instructions>\n\n"
        f"<policy>\n{domain_policy.strip()}\n</policy>"
    )


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine from synchronous code, safely handling an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def tau_tool_to_spec(tool: Tool) -> ToolSpec:
    """Convert a `tau2` `Tool` into our contract `ToolSpec`."""
    schema = tool.openai_schema
    func = schema.get("function") or {}
    name = str(func.get("name") or getattr(tool, "name", ""))
    description = str(func.get("description") or "")
    parameters = func.get("parameters") or {"type": "object", "properties": {}}
    return ToolSpec(name=name, description=description, input_schema=parameters)


def tau_messages_to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert `tau2` messages into OpenAI-style chat message dicts."""
    converted: list[dict[str, Any]] = []
    tool_names_by_id: dict[str, str] = {}

    def _append_tool_msg(tm: ToolMessage) -> None:
        item: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": tm.id,
            "content": tm.content or "",
        }
        tool_name = tool_names_by_id.get(tm.id)
        if tool_name:
            item["name"] = tool_name
        converted.append(item)

    for msg in messages:
        if isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": msg.content or ""})
        elif isinstance(msg, UserMessage):
            converted.append({"role": "user", "content": msg.content or ""})
        elif isinstance(msg, AssistantMessage):
            if msg.tool_calls:
                openai_tcs: list[dict[str, Any]] = []
                for tc in msg.tool_calls:
                    if tc.id:
                        tool_names_by_id[tc.id] = tc.name
                    openai_tcs.append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                    )
                converted.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": openai_tcs,
                    }
                )
            else:
                converted.append({"role": "assistant", "content": msg.content or ""})
        elif isinstance(msg, ToolMessage):
            _append_tool_msg(msg)
        elif isinstance(msg, MultiToolMessage):
            for tm in msg.tool_messages:
                _append_tool_msg(tm)
        else:
            raise TypeError(f"Unsupported tau2 message type: {type(msg).__name__}")

    return converted


def tool_message_to_result_dict(msg: ToolMessage) -> dict[str, Any]:
    """Normalize a `tau2` `ToolMessage` into a verifier-compatible result dictionary."""
    content = msg.content or ""
    if msg.error or content.lstrip().startswith("Error:"):
        return {"status": "error", "error": content or "tool error"}
    return {"status": "ok", "output": content}


class _DeferredToolExecutor:
    """Guardrail executor ensuring deferred `PolicyEngine` never executes tools internally."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(
            f"Internal tool execution was invoked for '{name}' while defer_tool_execution=True"
        )


class TauAgentState(BaseModel):
    """Half-duplex state persisted across `tau2` `Orchestrator` steps (`SPEC.md §16`)."""

    messages: list[APICompatibleMessage] = Field(default_factory=list)
    active_turn_state: State | None = None
    turn_index: int = 0


class TauPolicyAgent(HalfDuplexAgent[TauAgentState]):
    """`tau2` `HalfDuplexAgent` backed by our shared `PolicyEngine` (Track A)."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        routing_mode: RoutingMode = config.ROUTING_MODE,
        small_model: str | None = None,
        strong_model: str | None = None,
        small_think: bool | None = None,
        strong_think: bool | None = None,
        llm_client: LLMClient | None = None,
        trace_path: Path | None = None,
        task_id: str = "tau2",
        trial: int = 0,
        seed: int | None = None,
        max_steps_per_turn: int = config.TAU_MAX_STEPS_PER_TURN,
        max_llm_calls_per_turn: int = config.TAU_MAX_LLM_CALLS_PER_TURN,
        llm: str | None = None,
        llm_args: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.routing_mode: RoutingMode = routing_mode
        self.task_id: str = task_id
        self.trial: int = trial
        self.seed: int | None = seed
        self.max_steps_per_turn: int = max_steps_per_turn
        self.max_llm_calls_per_turn: int = max_llm_calls_per_turn
        self.llm: str | None = llm
        self.llm_args: dict[str, Any] = dict(llm_args or {})

        self._tool_specs: list[ToolSpec] = [tau_tool_to_spec(t) for t in tools]
        self._system_prompt: str = build_tau_system_prompt(domain_policy)
        self._rng: random.Random | None = random.Random(seed) if seed is not None else None

        resolved_small = small_model or config.SMALL_MODEL or config.TAU_SMALL_MODEL
        resolved_strong = strong_model or config.STRONG_MODEL or config.TAU_STRONG_MODEL
        resolved_small_think = config.TAU_SMALL_THINK if small_think is None else small_think
        resolved_strong_think = config.TAU_STRONG_THINK if strong_think is None else strong_think
        self.small_model: str = resolved_small
        self.strong_model: str = resolved_strong
        self.small_think: bool = resolved_small_think
        self.strong_think: bool = resolved_strong_think

        if llm_client is not None:
            self._llm_client: LLMClient = llm_client
        else:
            if resolved_small == resolved_strong:
                same_think = (
                    resolved_small_think
                    if routing_mode == "always_small"
                    else resolved_strong_think
                )
                think_map: dict[str, bool | None] = {resolved_small: same_think}
            else:
                think_map = {
                    resolved_small: resolved_small_think,
                    resolved_strong: resolved_strong_think,
                }
            self._llm_client = OllamaLLMClient(think=False, think_by_model=think_map)

        self._engine = PolicyEngine(
            self._llm_client,
            _DeferredToolExecutor(),
            self._tool_specs,
            small_model=resolved_small,
            strong_model=resolved_strong,
            system_prompt=self._system_prompt,
            trace_path=trace_path,
            rng=self._rng,
            defer_tool_execution=True,
        )

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def policy_engine(self) -> PolicyEngine:
        return self._engine

    def set_seed(self, seed: int) -> None:
        """Seed the RNG used when `routing_mode == 'random'`."""
        self.seed = seed
        self._rng = random.Random(seed)
        self._engine.set_rng(self._rng)

    def get_init_state(
        self, message_history: list[Message] | None = None
    ) -> TauAgentState:
        """Initialize `TauAgentState` from optional prior `tau2` history."""
        if message_history is None:
            message_history = []
        if not all(is_valid_agent_history_message(m) for m in message_history):
            raise ValueError(
                "Message history must contain only AssistantMessage, UserMessage, "
                "or ToolMessage to Agent."
            )
        return TauAgentState(
            messages=list(message_history),  # type: ignore[arg-type]
            active_turn_state=None,
            turn_index=0,
        )

    @staticmethod
    def _find_tool_call_for_message(
        active_state: State, tool_msg: ToolMessage
    ) -> ToolCall:
        pending = active_state.pending_tool_call
        if pending is not None and (not tool_msg.id or pending.id == tool_msg.id):
            return pending

        for msg in reversed(active_state.messages):
            if msg.get("role") != "assistant":
                continue
            for raw_tc in msg.get("tool_calls") or []:
                if raw_tc.get("id") == tool_msg.id:
                    func = raw_tc.get("function") or {}
                    raw_args = func.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                            if not isinstance(args, dict):
                                args = {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    return ToolCall(
                        id=str(raw_tc.get("id") or tool_msg.id),
                        name=str(func.get("name") or "unknown_tool"),
                        arguments=args,
                    )

        if pending is not None:
            return pending
        return ToolCall(id=tool_msg.id, name="unknown_tool", arguments={})

    async def _resume_tool_messages(
        self, active_state: State, tool_messages: list[ToolMessage]
    ) -> State:
        if not tool_messages:
            raise ValueError("MultiToolMessage contained no tool messages")

        cur_state = active_state
        for extra_tm in tool_messages[:-1]:
            tc = self._find_tool_call_for_message(cur_state, extra_tm)
            result_dict = tool_message_to_result_dict(extra_tm)
            tool_msg_dict = {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": json.dumps(result_dict, ensure_ascii=False),
            }
            cur_state = cur_state.model_copy(
                update={
                    "steps": cur_state.steps + 1,
                    "tool_calls": [*cur_state.tool_calls, tc.name],
                    "tool_results": [*cur_state.tool_results, result_dict],
                    "messages": [*cur_state.messages, tool_msg_dict],
                }
            )

        last_tm = tool_messages[-1]
        last_tc = self._find_tool_call_for_message(cur_state, last_tm)
        last_result = tool_message_to_result_dict(last_tm)
        return await self._engine.resume_external_turn(cur_state, last_tc, last_result)

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: TauAgentState
    ) -> tuple[AssistantMessage, TauAgentState]:
        """Advance the agent by one `tau2` `Orchestrator` step."""
        if isinstance(message, UserMessage):
            if message.is_audio:
                raise ValueError("User message cannot be audio for TauPolicyAgent.")
            state.messages.append(message)
            openai_messages = tau_messages_to_openai(list(state.messages))
            turn_state = _run_async(
                self._engine.start_external_turn(
                    openai_messages,
                    track="A",
                    task_id=self.task_id,
                    turn_index=state.turn_index,
                    trial=self.trial,
                    routing_mode=self.routing_mode,
                    max_steps=self.max_steps_per_turn,
                    max_llm_calls=self.max_llm_calls_per_turn,
                )
            )
        elif isinstance(message, (ToolMessage, MultiToolMessage)):
            tool_messages = (
                list(message.tool_messages)
                if isinstance(message, MultiToolMessage)
                else [message]
            )
            state.messages.extend(tool_messages)
            if state.active_turn_state is None:
                openai_messages = tau_messages_to_openai(list(state.messages))
                turn_state = _run_async(
                    self._engine.start_external_turn(
                        openai_messages,
                        track="A",
                        task_id=self.task_id,
                        turn_index=state.turn_index,
                        trial=self.trial,
                        routing_mode=self.routing_mode,
                        max_steps=self.max_steps_per_turn,
                        max_llm_calls=self.max_llm_calls_per_turn,
                    )
                )
            else:
                turn_state = _run_async(
                    self._resume_tool_messages(state.active_turn_state, tool_messages)
                )
        else:
            raise TypeError(f"Unsupported input message type: {type(message).__name__}")

        if turn_state.pending_tool_call is not None and turn_state.final is None:
            tc = turn_state.pending_tool_call
            assistant_msg = AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    TauToolCall(
                        id=tc.id,
                        name=tc.name,
                        arguments=dict(tc.arguments),
                        requestor="assistant",
                    )
                ],
            )
            state.messages.append(assistant_msg)
            state.active_turn_state = turn_state
            return assistant_msg, state

        raw_answer = turn_state.final.answer if turn_state.final is not None else ""
        cleaned_answer = (_strip_think_tags(raw_answer) or "").strip()
        if not cleaned_answer:
            logger.warning(
                "TauPolicyAgent returning fallback apology for empty/failed answer "
                "(task_id=%s, turn_index=%d, status=%s, error=%s)",
                self.task_id,
                state.turn_index,
                turn_state.final.status if turn_state.final else "none",
                turn_state.final.error if turn_state.final else None,
            )
            cleaned_answer = FALLBACK_ERROR_MESSAGE

        assistant_msg = AssistantMessage(
            role="assistant",
            content=cleaned_answer,
            tool_calls=None,
        )
        state.messages.append(assistant_msg)
        state.active_turn_state = None
        state.turn_index += 1
        return assistant_msg, state


_ALLOWED_FACTORY_KWARGS = frozenset(
    {
        "routing_mode",
        "small_model",
        "strong_model",
        "small_think",
        "strong_think",
        "llm_client",
        "trace_path",
        "task_id",
        "trial",
        "seed",
        "max_steps_per_turn",
        "max_llm_calls_per_turn",
        "llm",
        "llm_args",
    }
)


def create_tau_policy_agent(
    tools: list[Tool],
    domain_policy: str,
    **kwargs: Any,
) -> TauPolicyAgent:
    """`tau2` registry factory creating a `TauPolicyAgent`."""
    filtered: dict[str, Any] = {
        k: v for k, v in kwargs.items() if k in _ALLOWED_FACTORY_KWARGS
    }
    if "task_id" not in filtered and kwargs.get("task") is not None:
        task_id = getattr(kwargs["task"], "id", None)
        if task_id is not None:
            filtered["task_id"] = str(task_id)
    return TauPolicyAgent(tools=tools, domain_policy=domain_policy, **filtered)


def register_tau_policy_agent(name: str = DEFAULT_TAU_AGENT_NAME) -> str:
    """Idempotently register `create_tau_policy_agent` in `tau2.registry.registry`."""
    if registry.get_agent_factory(name) is None:
        registry.register_agent_factory(create_tau_policy_agent, name)
    return name
