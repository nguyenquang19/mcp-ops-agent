"""Tests for `src/cli.py` (`SPEC.md §13`).

Tests single-query (`-q`), `--show-trace`, exit codes (`0` vs `1`), multi-turn REPL
explicit `messages` passing (`exit` / `quit` / `EOFError`), and `build_track_b_runtime`
lazy wiring standalone with stubbed engines.
"""

from __future__ import annotations

import io
import sys
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from src import cli, config
from src.schemas import (
    FinalAnswer,
    GuardDecision,
    LLMCallRecord,
    RouteDecision,
    RouteFeatures,
    RoutingMode,
    State,
    TokenUsage,
    ToolSpec,
    Track,
    VerifierVerdict,
)
from src.telemetry import build_trace_record


class StubEngine:
    """Deterministic stub implementing `cli.TurnRunner` for standalone CLI testing."""

    def __init__(self, scripted_states: list[State]) -> None:
        self._scripted = list(scripted_states)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "track": track,
                "task_id": task_id,
                "turn_index": turn_index,
                "trial": trial,
                "routing_mode": routing_mode,
                "max_steps": max_steps,
                "max_llm_calls": max_llm_calls,
            }
        )
        template = self._scripted.pop(0)
        return template.model_copy(
            update={
                "track": track,
                "task_id": task_id,
                "turn_index": turn_index,
                "routing_mode": routing_mode or template.routing_mode,
                "messages": template.messages or [dict(m) for m in messages],
            },
            deep=True,
        )


def _make_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=110)
    return console, buf


def test_build_parser_flags_and_defaults() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "-q",
            "Quantos pedidos entregues?",
            "--mode",
            "cascade",
            "--model",
            "qwen3.5:4b",
            "--trace-path",
            "tmp/custom_traces.jsonl",
            "--show-trace",
            "--task-id",
            "demo-01",
        ]
    )
    assert args.query == "Quantos pedidos entregues?"
    assert args.mode == "cascade"
    assert args.model == "qwen3.5:4b"
    assert args.trace_path == Path("tmp/custom_traces.jsonl")
    assert args.show_trace is True
    assert args.task_id == "demo-01"

    defaults = parser.parse_args([])
    assert defaults.query is None
    assert defaults.mode is None
    assert defaults.model is None
    assert defaults.trace_path is None
    assert defaults.show_trace is False
    assert defaults.task_id == "cli"


def test_render_turn_result_ok_and_trace_table() -> None:
    console, buf = _make_console()
    state = State(
        track="B",
        task_id="cli-test",
        turn_index=0,
        routing_mode="adaptive",
        route=RouteDecision(
            mode="adaptive",
            tier="small",
            features=RouteFeatures(policy_keywords=True),
            reason="policy_only",
        ),
        tier="strong",
        escalated=True,
        retries_small=1,
        steps=2,
        llm_calls=[
            LLMCallRecord(
                model="qwen3.5:9b",
                tier="small",
                usage=TokenUsage(input_tokens=400, cached_input_tokens=0, output_tokens=80),
                latency_ms=150.0,
            )
        ],
        tool_calls=["search_policy"],
        guard_blocks=[
            GuardDecision(
                status="blocked",
                tool_name="submit_refund_ticket",
                rule="unconfirmed_write",
                reason="Confirm first",
            )
        ],
        verifier_actions=[VerifierVerdict(action="ok", reasons=[])],
        final=FinalAnswer(
            status="ok",
            answer="Você tem 7 dias para desistir da compra (CDC-art49).",
            citations=["CDC-art49"],
        ),
        started_at_ms=1000.0,
    )
    state.trace = build_trace_record(
        state,
        pricing={"qwen3.5:9b": {"input": 0.5, "cached_input": 0.1, "output": 1.5}},
        now_ms=1320.0,
    )

    cli.render_turn_result(state, console=console, show_trace=True)
    rendered = buf.getvalue()

    assert "Você tem 7 dias para desistir da compra" in rendered
    assert "CDC-art49" in rendered
    assert "Turn Trace" in rendered
    assert "adaptive" in rendered
    assert "search_policy" in rendered
    assert "submit_refund_ticket:unconfirmed_write" in rendered
    assert "400 / 0 / 80" in rendered
    assert "$0.000320" in rendered


def test_single_query_mode_exit_codes_and_factory_args(tmp_path: Path) -> None:
    captured_factory_kwargs: list[dict[str, Any]] = []

    ok_state = State(
        track="B",
        task_id="t-ok",
        routing_mode="always_strong",
        final=FinalAnswer(status="ok", answer="Total de 96.478 pedidos entregues."),
        started_at_ms=10.0,
    )
    stub_ok = StubEngine([ok_state])

    @asynccontextmanager
    async def ok_factory(
        *, model: str | None = None, trace_path: Path | None = None
    ) -> AsyncIterator[StubEngine]:
        captured_factory_kwargs.append({"model": model, "trace_path": trace_path})
        yield stub_ok

    console_ok, buf_ok = _make_console()
    custom_trace = tmp_path / "traces.jsonl"
    rc_ok = cli.main(
        [
            "-q",
            "Quantos pedidos foram entregues?",
            "--mode",
            "always_strong",
            "--model",
            "qwen3.5:14b",
            "--trace-path",
            str(custom_trace),
            "--show-trace",
            "--task-id",
            "t-ok",
        ],
        console=console_ok,
        runtime_factory=ok_factory,
    )
    assert rc_ok == 0
    assert captured_factory_kwargs == [{"model": "qwen3.5:14b", "trace_path": custom_trace}]
    assert len(stub_ok.calls) == 1
    assert stub_ok.calls[0]["routing_mode"] == "always_strong"
    assert stub_ok.calls[0]["task_id"] == "t-ok"
    assert stub_ok.calls[0]["turn_index"] == 0
    assert stub_ok.calls[0]["messages"] == [
        {"role": "user", "content": "Quantos pedidos foram entregues?"}
    ]
    assert "96.478" in buf_ok.getvalue()
    assert "Turn Trace" in buf_ok.getvalue()

    # Failed turn -> exit code 1
    fail_state = State(
        track="B",
        task_id="t-fail",
        routing_mode="adaptive",
        final=FinalAnswer(status="failed", answer="", error="tool_unavailable: sql"),
        started_at_ms=10.0,
    )
    stub_fail = StubEngine([fail_state])

    @asynccontextmanager
    async def fail_factory(
        *, model: str | None = None, trace_path: Path | None = None
    ) -> AsyncIterator[StubEngine]:
        yield stub_fail

    console_fail, buf_fail = _make_console()
    rc_fail = cli.main(
        ["-q", "Consulta impossível"],
        console=console_fail,
        runtime_factory=fail_factory,
    )
    assert rc_fail == 1
    assert "tool_unavailable: sql" in buf_fail.getvalue()


def test_repl_multi_turn_passes_messages_explicitly_without_checkpointer() -> None:
    turn0_state = State(
        track="B",
        task_id="repl-1",
        routing_mode="adaptive",
        final=FinalAnswer(
            status="ok",
            answer="Resumo: cancelar pedido ord_001. Você confirma o cancelamento?",
        ),
    )
    turn1_state = State(
        track="B",
        task_id="repl-1",
        routing_mode="adaptive",
        final=FinalAnswer(
            status="ok",
            answer="Solicitação de cancelamento registrada com sucesso.",
        ),
    )
    stub = StubEngine([turn0_state, turn1_state])

    @asynccontextmanager
    async def repl_factory(
        *, model: str | None = None, trace_path: Path | None = None
    ) -> AsyncIterator[StubEngine]:
        yield stub

    scripted_inputs = iter(
        [
            "   ",  # blank line ignored
            "Quero cancelar o pedido ord_001",
            "Sim, confirmo",
            "exit",
        ]
    )
    console, buf = _make_console()
    rc = cli.main(
        ["--task-id", "repl-1", "--mode", "adaptive"],
        console=console,
        runtime_factory=repl_factory,
        input_fn=lambda _prompt: next(scripted_inputs),
    )

    assert rc == 0
    assert len(stub.calls) == 2

    # Turn 0 receives only the first user message
    assert stub.calls[0]["turn_index"] == 0
    assert stub.calls[0]["messages"] == [
        {"role": "user", "content": "Quero cancelar o pedido ord_001"}
    ]

    # Turn 1 receives full prior history (user + assistant confirmation prompt + new user reply)
    assert stub.calls[1]["turn_index"] == 1
    assert stub.calls[1]["messages"] == [
        {"role": "user", "content": "Quero cancelar o pedido ord_001"},
        {
            "role": "assistant",
            "content": "Resumo: cancelar pedido ord_001. Você confirma o cancelamento?",
        },
        {"role": "user", "content": "Sim, confirmo"},
    ]
    output = buf.getvalue()
    assert "Solicitação de cancelamento registrada com sucesso." in output
    assert "Goodbye." in output


def test_repl_quit_and_eof_and_runtime_error() -> None:
    fail_turn = State(
        track="B",
        task_id="cli",
        routing_mode="adaptive",
        final=FinalAnswer(status="failed", answer="", error="max_llm_calls_exceeded"),
    )
    stub = StubEngine([fail_turn])

    @asynccontextmanager
    async def factory_one(
        *, model: str | None = None, trace_path: Path | None = None
    ) -> AsyncIterator[StubEngine]:
        yield stub

    inputs = iter(["Pergunta difícil", "QUIT"])
    console, _ = _make_console()
    assert (
        cli.main([], console=console, runtime_factory=factory_one, input_fn=lambda _: next(inputs))
        == 1
    )

    # EOFError immediately exits cleanly with 0
    def raise_eof(_prompt: str) -> str:
        raise EOFError

    console_eof, _ = _make_console()
    assert cli.main([], console=console_eof, runtime_factory=factory_one, input_fn=raise_eof) == 0

    # Runtime exception -> exit code 1 + CLI Error panel
    @asynccontextmanager
    async def broken_factory(
        *, model: str | None = None, trace_path: Path | None = None
    ) -> AsyncIterator[StubEngine]:
        raise RuntimeError("Ollama unreachable")
        yield stub  # pragma: no cover

    console_err, buf_err = _make_console()
    assert cli.main(["-q", "Oi"], console=console_err, runtime_factory=broken_factory) == 1
    assert "Ollama unreachable" in buf_err.getvalue()


async def test_build_track_b_runtime_lazy_policy_engine_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: dict[str, Any] = {}

    class FakeMCPManager:
        async def __aenter__(self) -> FakeMCPManager:
            events["mcp_entered"] = True
            return self

        async def __aexit__(self, *args: object) -> None:
            events["mcp_exited"] = True

        async def list_tools(self) -> list[ToolSpec]:
            return [ToolSpec(name="get_as_of_date", description="Return AS_OF_DATE")]

    class FakeOllamaClient:
        async def aclose(self) -> None:
            events["llm_closed"] = True

    class FakePolicyEngine:
        def __init__(self, llm: Any, tool_executor: Any, **kwargs: Any) -> None:
            events["engine_init"] = {"llm": llm, "tool_executor": tool_executor, **kwargs}

        async def run_turn(self, messages: list[dict[str, Any]], **kwargs: Any) -> State:
            return State(
                track="B",
                task_id="cli",
                routing_mode="adaptive",
                final=FinalAnswer(status="ok", answer="ok"),
            )

    fake_pe = types.ModuleType("src.core.policy_engine")
    fake_pe.TRACK_B_SYSTEM_PROMPT = "FAKE_TRACK_B_PROMPT"  # type: ignore[attr-defined]
    fake_pe.OllamaLLMClient = FakeOllamaClient  # type: ignore[attr-defined]
    fake_pe.PolicyEngine = FakePolicyEngine  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "src.core.policy_engine", fake_pe)
    monkeypatch.setattr(cli, "MCPClientManager", FakeMCPManager)
    monkeypatch.setattr(config, "STRONG_MODEL", None)
    monkeypatch.delenv("OLLAMA_STRONG_MODEL", raising=False)

    trace_path = tmp_path / "custom.jsonl"
    async with cli.build_track_b_runtime(model="qwen3.5:4b", trace_path=trace_path) as engine:
        assert isinstance(engine, FakePolicyEngine)
        assert events["mcp_entered"] is True
        init_kwargs = events["engine_init"]
        assert init_kwargs["small_model"] == "qwen3.5:4b"
        assert init_kwargs["strong_model"] == "qwen3.5:4b"
        assert init_kwargs["system_prompt"] == "FAKE_TRACK_B_PROMPT"
        assert init_kwargs["trace_path"] == trace_path
        assert len(init_kwargs["tools"]) == 1

    assert events["llm_closed"] is True
    assert events["mcp_exited"] is True
