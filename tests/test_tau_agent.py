"""Offline unit tests and tau2 retail smoke test for src/tau_agent.py (SPEC.md §16)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src import config

# Set before importing `tau2` so `DATA_DIR` and `litellm` resolve offline/locally.
os.environ.setdefault("TAU2_DATA_DIR", str(config.TAU2_DATA_DIR))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest  # noqa: E402
from tau2.agent.base_agent import validate_message_format_default  # noqa: E402
from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.message import ToolCall as TauToolCall  # noqa: E402
from tau2.data_model.semantic_communication import (  # noqa: E402
    CommunicateScorer,
    CommunicateScoring,
)
from tau2.environment.tool import Tool, as_tool  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.simulation import run_simulation  # noqa: E402
from tau2.user.user_simulator_base import HalfDuplexUser, UserState  # noqa: E402

from src import config  # noqa: E402
from src.schemas import LLMResponse, TokenUsage, ToolCall, ToolSpec  # noqa: E402
from src.tau_agent import (  # noqa: E402
    DEFAULT_TAU_AGENT_NAME,
    FALLBACK_ERROR_MESSAGE,
    TauPolicyAgent,
    create_tau_policy_agent,
    register_tau_policy_agent,
    tau_messages_to_openai,
    tau_tool_to_spec,
    tool_message_to_result_dict,
)
from src.telemetry import load_traces  # noqa: E402


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        model: str,
        temperature: float = config.LLM_TEMPERATURE,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "model": model})
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        return self._responses.pop(0)


def _make_sample_tau_tools() -> list[Tool]:
    def get_order_details(order_id: str) -> str:
        """Return order details for a given order ID.

        Args:
            order_id: The order id such as '#W1234'.
        """
        return f"order:{order_id}"

    def cancel_pending_order(order_id: str, reason: str) -> str:
        """Cancel a pending order after explicit user confirmation.

        Args:
            order_id: The order id such as '#W1234'.
            reason: Cancellation reason ('no longer needed' or 'ordered by mistake').
        """
        return f"cancelled:{order_id}:{reason}"

    return [as_tool(get_order_details), as_tool(cancel_pending_order)]


class ScriptedTauUser(HalfDuplexUser[UserState]):
    """Deterministic user simulator for offline/smoke Orchestrator testing."""

    def __init__(self, utterances: list[str]) -> None:
        super().__init__()
        self._utterances = list(utterances)
        self._idx = 0

    def get_init_state(self, message_history: list[Message] | None = None) -> UserState:
        return UserState(
            system_messages=[SystemMessage(role="system", content="scripted user")],
            messages=list(message_history or []),  # type: ignore[arg-type]
        )

    def set_seed(self, seed: int) -> None:
        return None

    def generate_next_message(
        self, message: Any, state: UserState
    ) -> tuple[UserMessage, UserState]:
        state.messages.append(message)
        if self._idx >= len(self._utterances):
            text = "###STOP###"
        else:
            text = self._utterances[self._idx]
            self._idx += 1
        reply = UserMessage(role="user", content=text)
        state.messages.append(reply)
        return reply, state


class TestTauConversions:
    def test_tau_tool_to_spec_extracts_openai_schema(self) -> None:
        tools = _make_sample_tau_tools()
        spec = tau_tool_to_spec(tools[1])
        assert spec.name == "cancel_pending_order"
        assert "Cancel a pending order" in spec.description
        assert spec.input_schema["type"] == "object"
        assert set(spec.input_schema["required"]) == {"order_id", "reason"}
        assert "order_id" in spec.input_schema["properties"]

    def test_tau_messages_to_openai_handles_all_types(self) -> None:
        msgs: list[Message] = [
            SystemMessage(role="system", content="sys"),
            UserMessage(role="user", content="check #W1"),
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    TauToolCall(
                        id="tc_1",
                        name="get_order_details",
                        arguments={"order_id": "#W1"},
                        requestor="assistant",
                    )
                ],
            ),
            ToolMessage(id="tc_1", role="tool", content='{"status": "pending"}'),
            MultiToolMessage(
                role="tool",
                tool_messages=[
                    ToolMessage(id="tc_1", role="tool", content="extra"),
                ],
            ),
            AssistantMessage(role="assistant", content="It is pending."),
        ]
        out = tau_messages_to_openai(msgs)
        assert out[0] == {"role": "system", "content": "sys"}
        assert out[1] == {"role": "user", "content": "check #W1"}
        assert out[2]["role"] == "assistant"
        assert out[2]["content"] == ""
        assert out[2]["tool_calls"][0]["function"]["name"] == "get_order_details"
        assert out[3] == {
            "role": "tool",
            "tool_call_id": "tc_1",
            "content": '{"status": "pending"}',
            "name": "get_order_details",
        }
        assert out[4]["role"] == "tool" and out[4]["name"] == "get_order_details"
        assert out[5] == {"role": "assistant", "content": "It is pending."}

    def test_tool_message_to_result_dict(self) -> None:
        ok = ToolMessage(id="t1", role="tool", content='{"status": "pending"}', error=False)
        assert tool_message_to_result_dict(ok) == {
            "status": "ok",
            "output": '{"status": "pending"}',
        }

        err_flag = ToolMessage(id="t2", role="tool", content="Boom", error=True)
        assert tool_message_to_result_dict(err_flag) == {
            "status": "error",
            "error": "Boom",
        }

        err_prefix = ToolMessage(id="t3", role="tool", content="Error: Order not found")
        assert tool_message_to_result_dict(err_prefix) == {
            "status": "error",
            "error": "Error: Order not found",
        }


class TestTauPolicyAgentOffline:
    def test_per_turn_routing_single_trace_and_message_format(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core import policy_engine as pe_mod

        route_calls = 0
        orig_route = pe_mod.route_turn

        def counting_route(*args: Any, **kwargs: Any) -> Any:
            nonlocal route_calls
            route_calls += 1
            return orig_route(*args, **kwargs)

        monkeypatch.setattr(pe_mod, "route_turn", counting_route)

        trace_path = tmp_path / "traces.jsonl"
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    content="internal thought before tool",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="get_order_details",
                            arguments={"order_id": "#W100"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=50, output_tokens=10),
                ),
                LLMResponse(
                    model="small-m",
                    content="stray reasoning</think>\nOrder #W100 is pending.",
                    usage=TokenUsage(input_tokens=80, output_tokens=12),
                ),
                LLMResponse(
                    model="small-m",
                    content="Happy to help!",
                    usage=TokenUsage(input_tokens=90, output_tokens=6),
                ),
            ]
        )

        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Retail policy text.",
            routing_mode="adaptive",
            small_model="small-m",
            strong_model="strong-m",
            llm_client=llm,
            trace_path=trace_path,
            task_id="t_route",
            trial=0,
        )
        state = agent.get_init_state([AssistantMessage(role="assistant", content="Hi!")])

        # Turn 0, hop 1: UserMessage -> tool call
        msg1, state = agent.generate_next_message(
            UserMessage(role="user", content="What is the status of #W100?"), state
        )
        assert route_calls == 1
        assert validate_message_format_default(msg1)[0] is True
        assert msg1.content is None
        assert msg1.tool_calls is not None and len(msg1.tool_calls) == 1
        assert msg1.tool_calls[0].name == "get_order_details"
        assert state.active_turn_state is not None
        assert state.turn_index == 0
        assert load_traces(trace_path) == []

        # Turn 0, hop 2: ToolMessage -> final text (router must NOT re-run)
        msg2, state = agent.generate_next_message(
            ToolMessage(id="call_1", role="tool", content='{"status": "pending"}'), state
        )
        assert route_calls == 1
        assert validate_message_format_default(msg2)[0] is True
        assert msg2.tool_calls is None
        assert msg2.content == "Order #W100 is pending."
        assert "</think>" not in (msg2.content or "")
        assert state.active_turn_state is None
        assert state.turn_index == 1

        # Turn 1: direct text reply
        msg3, state = agent.generate_next_message(
            UserMessage(role="user", content="Thanks!"), state
        )
        assert route_calls == 2
        assert validate_message_format_default(msg3)[0] is True
        assert msg3.content == "Happy to help!"
        assert state.turn_index == 2

        traces = load_traces(trace_path)
        assert len(traces) == 2
        assert [t.turn_index for t in traces] == [0, 1]
        assert traces[0].steps == 1
        assert traces[0].tool_calls == ["get_order_details"]
        assert traces[0].input_tokens == 130
        assert traces[1].steps == 0

    def test_pre_tool_guard_blocks_unconfirmed_cancel_and_confirmation_unlocks(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "traces.jsonl"
        llm = ScriptedLLM(
            [
                # Turn 0: LLM rashly attempts write without confirmation -> blocked internally
                LLMResponse(
                    model="strong-m",
                    tool_calls=[
                        ToolCall(
                            id="w_blocked",
                            name="cancel_pending_order",
                            arguments={"order_id": "#W555", "reason": "no longer needed"},
                        )
                    ],
                ),
                # Turn 0: LLM recovers and asks customer to confirm
                LLMResponse(
                    model="strong-m",
                    content=(
                        "Before I proceed, can you confirm you want to cancel order #W555 "
                        "(reason: no longer needed)?"
                    ),
                ),
                # Turn 1 (after user confirms): LLM calls write tool -> allowed out to Orchestrator
                LLMResponse(
                    model="strong-m",
                    tool_calls=[
                        ToolCall(
                            id="w_ok",
                            name="cancel_pending_order",
                            arguments={"order_id": "#W555", "reason": "no longer needed"},
                        )
                    ],
                ),
                # Turn 1: after Orchestrator executes tool
                LLMResponse(
                    model="strong-m",
                    content="Order #W555 has been cancelled.",
                ),
            ]
        )

        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Always ask before canceling.",
            routing_mode="adaptive",
            small_model="small-m",
            strong_model="strong-m",
            llm_client=llm,
            trace_path=trace_path,
            task_id="t_guard",
        )
        state = agent.get_init_state()

        # Turn 0: unconfirmed write must NEVER reach Orchestrator
        msg0, state = agent.generate_next_message(
            UserMessage(role="user", content="Cancel my order #W555, I no longer need it."),
            state,
        )
        assert validate_message_format_default(msg0)[0] is True
        assert msg0.is_tool_call() is False
        assert "confirm" in (msg0.content or "").lower()
        assert state.active_turn_state is None
        assert state.turn_index == 1

        # Turn 1: natural English confirmation unlocks the write tool
        msg1, state = agent.generate_next_message(
            UserMessage(role="user", content="Yeah, absolutely, please do!"),
            state,
        )
        assert validate_message_format_default(msg1)[0] is True
        assert msg1.content is None
        assert msg1.tool_calls is not None
        assert msg1.tool_calls[0].name == "cancel_pending_order"
        assert state.active_turn_state is not None

        msg2, state = agent.generate_next_message(
            ToolMessage(id="w_ok", role="tool", content='{"status": "cancelled"}'),
            state,
        )
        assert validate_message_format_default(msg2)[0] is True
        assert msg2.content == "Order #W555 has been cancelled."
        assert state.active_turn_state is None
        assert state.turn_index == 2

        traces = load_traces(trace_path)
        assert len(traces) == 2
        assert len(traces[0].guard_blocks) == 1
        assert traces[0].guard_blocks[0].rule == "unconfirmed_write"
        assert traces[0].tool_calls == []
        assert traces[1].guard_blocks == []
        assert traces[1].tool_calls == ["cancel_pending_order"]

    def test_post_verifier_retries_and_escalates_on_tool_error_and_parse_error(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "traces.jsonl"
        llm = ScriptedLLM(
            [
                # Turn 0: cascade -> small tool call -> error -> retry small -> error -> escalate
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="e1",
                            name="get_order_details",
                            arguments={"order_id": "W1"},
                        )
                    ],
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="e2",
                            name="get_order_details",
                            arguments={"order_id": "W2"},
                        )
                    ],
                ),
                LLMResponse(
                    model="strong-m",
                    content="I could not locate that order; please verify the order ID.",
                ),
                # Turn 1: parse_error on small -> immediate escalation to strong
                LLMResponse(
                    model="small-m",
                    parse_error="invalid JSON in tool arguments",
                ),
                LLMResponse(
                    model="strong-m",
                    content="Recovered on strong model after parse error.",
                ),
            ]
        )

        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Retail policy.",
            routing_mode="cascade",
            small_model="small-m",
            strong_model="strong-m",
            llm_client=llm,
            trace_path=trace_path,
            task_id="t_verify",
        )
        state = agent.get_init_state()

        m1, state = agent.generate_next_message(
            UserMessage(role="user", content="Check my order"), state
        )
        assert m1.tool_calls is not None and m1.tool_calls[0].id == "e1"

        m2, state = agent.generate_next_message(
            ToolMessage(id="e1", role="tool", content="Error: Order not found", error=True),
            state,
        )
        assert m2.tool_calls is not None and m2.tool_calls[0].id == "e2"

        m3, state = agent.generate_next_message(
            ToolMessage(id="e2", role="tool", content="Error: Order not found", error=True),
            state,
        )
        assert validate_message_format_default(m3)[0] is True
        assert m3.tool_calls is None
        assert llm.calls[0]["model"] == "small-m"
        assert llm.calls[1]["model"] == "small-m"
        assert llm.calls[2]["model"] == "strong-m"

        # Turn 1: parse_error immediately escalates
        m4, state = agent.generate_next_message(
            UserMessage(role="user", content="Try again"), state
        )
        assert m4.content == "Recovered on strong model after parse error."
        assert llm.calls[3]["model"] == "small-m"
        assert llm.calls[4]["model"] == "strong-m"

        traces = load_traces(trace_path)
        assert len(traces) == 2
        assert traces[0].escalated is True and traces[0].retries == 1 and traces[0].steps == 2
        assert traces[1].escalated is True and traces[1].retries == 0

    def test_failed_empty_answer_returns_safe_apology_with_failed_trace(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "traces.jsonl"
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="get_order_details",
                            arguments={"order_id": "#W1"},
                        )
                    ],
                )
            ]
        )
        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Retail policy.",
            routing_mode="always_small",
            small_model="small-m",
            llm_client=llm,
            trace_path=trace_path,
            task_id="t_fail",
            max_steps_per_turn=0,
        )
        state = agent.get_init_state()
        msg, state = agent.generate_next_message(
            UserMessage(role="user", content="Check #W1"), state
        )
        assert validate_message_format_default(msg)[0] is True
        assert msg.content == FALLBACK_ERROR_MESSAGE
        assert msg.tool_calls is None
        assert state.active_turn_state is None
        assert state.turn_index == 1

        traces = load_traces(trace_path)
        assert len(traces) == 1
        assert traces[0].status == "failed"
        assert traces[0].error is not None and "max_steps" in traces[0].error

    def test_registry_registration_idempotent_and_seed_deterministic(
        self, tmp_path: Path
    ) -> None:
        name1 = register_tau_policy_agent()
        name2 = register_tau_policy_agent()
        assert name1 == DEFAULT_TAU_AGENT_NAME
        assert name2 == DEFAULT_TAU_AGENT_NAME
        assert registry.get_agent_factory(DEFAULT_TAU_AGENT_NAME) is create_tau_policy_agent

        tiers_runs: list[list[str]] = []
        for idx in range(2):
            llm = ScriptedLLM(
                [LLMResponse(model="m", content=f"reply {i}") for i in range(6)]
            )
            agent = create_tau_policy_agent(
                tools=_make_sample_tau_tools(),
                domain_policy="Policy",
                routing_mode="random",
                small_model="small-m",
                strong_model="strong-m",
                llm_client=llm,
                trace_path=tmp_path / f"seed_{idx}.jsonl",
                audio_native_config=None,  # ignored tau2 runner kwarg
                audio_taps_dir=None,  # ignored tau2 runner kwarg
            )
            agent.set_seed(12345)
            state = agent.get_init_state()
            for turn in range(6):
                _, state = agent.generate_next_message(
                    UserMessage(role="user", content=f"hi {turn}"), state
                )
            tiers_runs.append([c["model"] for c in llm.calls])

        assert tiers_runs[0] == tiers_runs[1]

    async def test_run_async_safe_inside_running_event_loop(self, tmp_path: Path) -> None:
        llm = ScriptedLLM([LLMResponse(model="small-m", content="All good.")])
        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Policy",
            routing_mode="always_small",
            small_model="small-m",
            llm_client=llm,
            trace_path=tmp_path / "loop.jsonl",
            task_id="t_loop",
        )
        state = agent.get_init_state()
        msg, state = agent.generate_next_message(UserMessage(role="user", content="Hi"), state)
        assert msg.content == "All good."
        assert state.turn_index == 1

    def test_tau_policy_agent_configures_per_model_think(self, tmp_path: Path) -> None:
        from src.core.policy_engine import OllamaLLMClient

        agent = TauPolicyAgent(
            tools=_make_sample_tau_tools(),
            domain_policy="Policy",
            routing_mode="adaptive",
            small_model="qwen2.5:3b",
            strong_model="qwen3:14b",
            small_think=False,
            strong_think=True,
            trace_path=tmp_path / "think.jsonl",
        )
        assert isinstance(agent._llm_client, OllamaLLMClient)
        assert agent._llm_client.think_by_model == {
            "qwen2.5:3b": False,
            "qwen3:14b": True,
        }

        same_small = create_tau_policy_agent(
            tools=_make_sample_tau_tools(),
            domain_policy="Policy",
            routing_mode="always_small",
            small_model="qwen3:14b",
            strong_model="qwen3:14b",
            small_think=False,
            strong_think=True,
            trace_path=tmp_path / "same_small.jsonl",
        )
        assert isinstance(same_small._llm_client, OllamaLLMClient)
        assert same_small._llm_client.think_by_model == {"qwen3:14b": False}


@pytest.mark.needs_tau2
def test_retail_orchestrator_run_simulation_smoke(tmp_path: Path) -> None:
    from tau2.data_model.tasks import RewardType
    from tau2.domains.retail.environment import get_environment, get_tasks

    env = get_environment()
    tasks = {t.id: t for t in get_tasks("base")}
    task = tasks["69"].model_copy(deep=True)
    if task.evaluation_criteria is not None and task.evaluation_criteria.reward_basis:
        normalized_basis: list[RewardType] = []
        for basis in task.evaluation_criteria.reward_basis:
            mapped = RewardType.COMMUNICATE if basis == RewardType.NL_ASSERTION else basis
            if mapped not in normalized_basis:
                normalized_basis.append(mapped)
        task.evaluation_criteria.reward_basis = normalized_basis

    trace_path = tmp_path / "retail_smoke_traces.jsonl"
    llm = ScriptedLLM(
        [
            # Turn 0: lookup user -> lookup details -> lookup order -> unconfirmed cancel blocked
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(
                        id="r1",
                        name="find_user_id_by_name_zip",
                        arguments={"first_name": "Emma", "last_name": "Smith", "zip": "10192"},
                    )
                ],
                usage=TokenUsage(input_tokens=100, output_tokens=20),
            ),
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(
                        id="r2",
                        name="get_user_details",
                        arguments={"user_id": "emma_smith_8564"},
                    )
                ],
                usage=TokenUsage(input_tokens=120, output_tokens=15),
            ),
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(
                        id="r3",
                        name="get_order_details",
                        arguments={"order_id": "#W2417020"},
                    )
                ],
                usage=TokenUsage(input_tokens=150, output_tokens=15),
            ),
            # Attempt write before confirmation -> pre_tool_guard blocks internally!
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(
                        id="w_premature",
                        name="cancel_pending_order",
                        arguments={"order_id": "#W2417020", "reason": "no longer needed"},
                    )
                ],
                usage=TokenUsage(input_tokens=180, output_tokens=20),
            ),
            # Agent asks customer to confirm
            LLMResponse(
                model="strong-m",
                content=(
                    "Your order #W2417020 is currently pending. Would you like me to confirm "
                    "canceling order #W2417020 for reason 'no longer needed'?"
                ),
                usage=TokenUsage(input_tokens=200, output_tokens=30),
            ),
            # Turn 1 (after user confirmation): execute cancel_pending_order -> reply
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(
                        id="w_confirmed",
                        name="cancel_pending_order",
                        arguments={"order_id": "#W2417020", "reason": "no longer needed"},
                    )
                ],
                usage=TokenUsage(input_tokens=220, output_tokens=20),
            ),
            LLMResponse(
                model="strong-m",
                content="Your pending order #W2417020 has been cancelled and refunded.",
                usage=TokenUsage(input_tokens=250, output_tokens=20),
            ),
        ]
    )

    agent = TauPolicyAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        routing_mode="adaptive",
        small_model="small-m",
        strong_model="strong-m",
        llm_client=llm,
        trace_path=trace_path,
        task_id=task.id,
        trial=0,
    )
    user = ScriptedTauUser(
        [
            (
                "Hi! I am Emma Smith in zip 10192. I want to cancel my laptop order "
                "because it is no longer needed."
            ),
            "Yes, please go ahead and cancel order #W2417020.",
            "Thanks so much! ###STOP###",
        ]
    )

    orchestrator = Orchestrator(
        domain="retail",
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=30,
        max_errors=5,
        validate_communication=True,
    )
    sim = run_simulation(
        orchestrator,
        evaluation_type=EvaluationType.ALL,
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )

    assert sim.termination_reason == "user_stop"
    assert sim.reward_info is not None
    assert sim.reward_info.db_check is not None
    assert sim.reward_info.db_check.db_match is True
    assert sim.reward_info.reward == pytest.approx(1.0)

    # Confirm premature cancel never leaked to Orchestrator trajectory
    cancel_calls = [
        tc
        for msg in sim.messages
        if isinstance(msg, AssistantMessage) and msg.tool_calls
        for tc in msg.tool_calls
        if tc.name == "cancel_pending_order"
    ]
    assert len(cancel_calls) == 1
    assert cancel_calls[0].id == "w_confirmed"

    traces = load_traces(trace_path)
    assert len(traces) == 2
    assert traces[0].task_id == "69"
    assert traces[0].turn_index == 0
    assert traces[0].tool_calls == [
        "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
    ]
    assert len(traces[0].guard_blocks) == 1
    assert traces[0].guard_blocks[0].rule == "unconfirmed_write"

    assert traces[1].turn_index == 1
    assert traces[1].tool_calls == ["cancel_pending_order"]
    assert traces[1].guard_blocks == []
