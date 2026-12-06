"""Unit and end-to-end tests for src/core/policy_engine.py (SPEC.md §11)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src import config
from src.core.policy_engine import (
    OllamaLLMClient,
    PolicyEngine,
    _strip_think_tags,
    resolve_model,
)
from src.schemas import (
    LLMResponse,
    RouteFeatures,
    State,
    TokenUsage,
    ToolCall,
    ToolSpec,
    TraceRecord,
)


def _dummy_trace_builder(state: State, **_kwargs: Any) -> TraceRecord:
    return TraceRecord(
        trace_id="test-trace",
        timestamp="2026-01-01T00:00:00Z",
        track=state.track,
        task_id=state.task_id,
        turn_index=state.turn_index,
        trial=state.trial,
        routing_mode=state.routing_mode,
        route_features=state.route.features if state.route else RouteFeatures(),
        initial_tier=state.route.tier if state.route else state.tier,
        escalated=state.escalated,
        retries=state.retries_small + state.retries_strong,
        steps=state.steps,
        llm_calls=state.llm_calls,
        tool_calls=state.tool_calls,
        guard_blocks=state.guard_blocks,
        verifier_actions=state.verifier_actions,
        input_tokens=sum(c.usage.input_tokens for c in state.llm_calls),
        cached_input_tokens=sum(c.usage.cached_input_tokens for c in state.llm_calls),
        output_tokens=sum(c.usage.output_tokens for c in state.llm_calls),
        cost_usd=None,
        latency_ms=1.0,
        status=state.final.status if state.final else "failed",
        error=state.final.error if state.final else None,
    )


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


class ScriptedTools:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.invocations: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.invocations.append((name, arguments))
        return await self._handler(name, arguments)


def _sample_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="run_readonly_sql",
            description="Run read-only SQL",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1}},
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="search_policy",
            description="Search Brazilian consumer law",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="cancel_order",
            description="Cancel order (write)",
            input_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string", "minLength": 1}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        ),
    ]


class TestResolveModel:
    def test_precedence_and_invalid_tier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "SMALL_MODEL", "api-small")
        monkeypatch.setattr(config, "STRONG_MODEL", "api-strong")
        assert resolve_model("small", small_model="override-s") == "override-s"
        assert resolve_model("small") == "api-small"
        assert resolve_model("strong") == "api-strong"

        monkeypatch.setattr(config, "SMALL_MODEL", None)
        monkeypatch.setattr(config, "STRONG_MODEL", None)
        assert resolve_model("small") == config.OLLAMA_DEV_MODEL
        assert resolve_model("strong") == config.OLLAMA_STRONG_MODEL

        with pytest.raises(ValueError):
            resolve_model("medium")  # type: ignore[arg-type]


class TestOllamaLLMClient:
    async def test_payload_usage_and_tool_calls(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["json"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.5:9b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "run_readonly_sql",
                                    "arguments": {"query": "SELECT 1"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 120,
                    "eval_count": 30,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OllamaLLMClient(base_url="http://localhost:11434", client=http_client)
            resp = await client.complete(
                [{"role": "user", "content": "oi"}],
                _sample_tools()[:1],
                model="qwen3.5:9b",
            )

        assert captured["url"] == "http://localhost:11434/api/chat"
        assert captured["json"]["stream"] is False
        assert captured["json"]["think"] is False
        assert captured["json"]["options"] == {
            "temperature": 0.0,
            "num_ctx": config.OLLAMA_NUM_CTX,
        }
        assert captured["json"]["tools"][0]["function"]["name"] == "run_readonly_sql"
        assert resp.usage == TokenUsage(input_tokens=120, cached_input_tokens=0, output_tokens=30)
        assert resp.latency_ms >= 0.0
        assert resp.parse_error is None
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].arguments == {"query": "SELECT 1"}

    async def test_malformed_json_tool_args_sets_parse_error(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.5:9b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "run_readonly_sql", "arguments": "{broken"}}
                        ],
                    },
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OllamaLLMClient(base_url="http://localhost:11434", client=http_client)
            resp = await client.complete([{"role": "user", "content": "oi"}], model="qwen3.5:9b")

        assert resp.parse_error is not None
        assert "invalid JSON" in resp.parse_error
        assert resp.tool_calls == []

    async def test_http_and_connection_errors_raise_explicitly(self) -> None:
        def http_500(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="internal server error")

        async with httpx.AsyncClient(transport=httpx.MockTransport(http_500)) as http_client:
            client = OllamaLLMClient(base_url="http://localhost:11434", client=http_client)
            with pytest.raises(RuntimeError, match="500"):
                await client.complete([{"role": "user", "content": "oi"}], model="qwen3.5:9b")

        def conn_err(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(conn_err)) as http_client:
            client = OllamaLLMClient(base_url="http://localhost:11434", client=http_client)
            with pytest.raises(RuntimeError, match="connection error"):
                await client.complete([{"role": "user", "content": "oi"}], model="qwen3.5:9b")

    async def test_per_model_think_control_and_none_omission(self) -> None:
        captured_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(payload)
            return httpx.Response(
                200,
                json={
                    "model": payload["model"],
                    "message": {"role": "assistant", "content": "ok", "thinking": "chain"},
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OllamaLLMClient(
                base_url="http://localhost:11434",
                client=http_client,
                think=False,
                think_by_model={"qwen3:14b": True, "qwen2.5:3b": None},
            )
            await client.complete([{"role": "user", "content": "hi"}], model="qwen3:14b")
            await client.complete([{"role": "user", "content": "hi"}], model="qwen2.5:3b")
            await client.complete([{"role": "user", "content": "hi"}], model="qwen3:4b-instruct")

        assert captured_payloads[0]["think"] is True
        assert "think" not in captured_payloads[1]
        assert captured_payloads[2]["think"] is False


class TestPolicyEngine:
    async def test_sql_error_retry_then_rag_citation_ok(self) -> None:
        written: list[TraceRecord] = []
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="run_readonly_sql",
                            arguments={"query": "SELECT bad_col FROM orders"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="t2",
                            name="run_readonly_sql",
                            arguments={"query": "SELECT order_status FROM orders LIMIT 1"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=15, output_tokens=6),
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="t3",
                            name="search_policy",
                            arguments={"query": "direito de arrependimento"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=20, output_tokens=7),
                ),
                LLMResponse(
                    model="small-m",
                    content="Seu pedido está delivered. Conforme CDC-art49, há prazo de 7 dias.",
                    usage=TokenUsage(input_tokens=25, output_tokens=12),
                ),
            ]
        )

        async def tool_handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "run_readonly_sql":
                if "bad_col" in args["query"]:
                    return {"status": "error", "error": "no such column: bad_col"}
                return {
                    "status": "ok",
                    "columns": ["order_status"],
                    "rows": [["delivered"]],
                    "row_count": 1,
                }
            return {"status": "ok", "hits": [{"chunk_id": "CDC-art49", "text": "Art. 49..."}]}

        engine = PolicyEngine(
            llm,
            ScriptedTools(tool_handler),
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=written.append,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": "Qual o status do meu pedido?"}],
            routing_mode="adaptive",
        )
        assert state.final is not None
        assert state.final.status == "ok"
        assert state.final.citations == ["CDC-art49"]
        assert state.retries_small == 1
        assert state.escalated is False
        assert state.steps == 3
        assert len(state.llm_calls) == 4
        assert len(written) == 1 and written[0].status == "ok"

    async def test_unconfirmed_write_blocked_without_burning_retries_then_asks_user(self) -> None:
        written: list[TraceRecord] = []
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="strong-m",
                    tool_calls=[
                        ToolCall(id="w1", name="cancel_order", arguments={"order_id": "#W1234"})
                    ],
                ),
                LLMResponse(
                    model="strong-m",
                    content="Você confirma o cancelamento do pedido #W1234?",
                ),
            ]
        )
        tools = ScriptedTools(lambda *_args: None)
        engine = PolicyEngine(
            llm,
            tools,
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=written.append,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": "Cancele o pedido #W1234"}],
            routing_mode="adaptive",
        )
        assert state.final is not None
        assert state.final.status == "ok"
        assert "confirma" in state.final.answer.lower()
        assert tools.invocations == []
        assert state.steps == 0
        assert state.retries_small == 0 and state.retries_strong == 0
        assert len(state.guard_blocks) == 1
        assert state.guard_blocks[0].rule == "unconfirmed_write"

    async def test_confirmed_write_is_allowed(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="strong-m",
                    tool_calls=[
                        ToolCall(id="w1", name="cancel_order", arguments={"order_id": "#W1234"})
                    ],
                ),
                LLMResponse(model="strong-m", content="Pedido #W1234 cancelado com sucesso."),
            ]
        )

        async def tool_handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok", "cancelled": args["order_id"]}

        tools = ScriptedTools(tool_handler)
        engine = PolicyEngine(
            llm,
            tools,
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state = await engine.run_turn(
            [
                {"role": "user", "content": "Cancele o pedido #W1234"},
                {"role": "assistant", "content": "Deseja confirmar o cancelamento de #W1234?"},
                {"role": "user", "content": "Sim, confirmo"},
            ],
            routing_mode="adaptive",
        )
        assert state.final is not None and state.final.status == "ok"
        assert tools.invocations == [("cancel_order", {"order_id": "#W1234"})]
        assert state.guard_blocks == []

    async def test_malformed_json_on_small_escalates_immediately(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(model="small-m", parse_error="invalid JSON in tool arguments"),
                LLMResponse(model="strong-m", content="Resposta correta do modelo forte."),
            ]
        )
        engine = PolicyEngine(
            llm,
            ScriptedTools(lambda *_a: None),
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": "Oi"}],
            routing_mode="cascade",
        )
        assert state.final is not None and state.final.status == "ok"
        assert state.escalated is True
        assert state.tier == "strong"
        assert state.retries_small == 0
        assert llm.calls[0]["model"] == "small-m"
        assert llm.calls[1]["model"] == "strong-m"

    async def test_max_steps_and_max_llm_calls_exhaustion(self) -> None:
        # max_steps exhaustion when LLM refuses to stop calling tools
        infinite_tool_calls = [
            LLMResponse(
                model="small-m",
                tool_calls=[
                    ToolCall(id=f"c{i}", name="run_readonly_sql", arguments={"query": "SELECT 1"})
                ],
            )
            for i in range(5)
        ]

        async def ok_sql(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok", "columns": ["1"], "rows": [[1]], "row_count": 1}

        engine_steps = PolicyEngine(
            ScriptedLLM(infinite_tool_calls),
            ScriptedTools(ok_sql),
            _sample_tools(),
            small_model="small-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        res_steps = await engine_steps.run_turn(
            [{"role": "user", "content": "Oi"}],
            routing_mode="always_small",
            max_steps=2,
            max_llm_calls=8,
        )
        assert res_steps.final is not None
        assert res_steps.final.status == "failed"
        assert "max_steps" in (res_steps.final.error or "")

        # max_llm_calls exhaustion via repeated unconfirmed_write loop
        write_loop = [
            LLMResponse(
                model="strong-m",
                tool_calls=[
                    ToolCall(id=f"w{i}", name="cancel_order", arguments={"order_id": "#W1"})
                ],
            )
            for i in range(4)
        ]
        engine_llm = PolicyEngine(
            ScriptedLLM(write_loop),
            ScriptedTools(ok_sql),
            _sample_tools(),
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        res_llm = await engine_llm.run_turn(
            [{"role": "user", "content": "Cancele #W1"}],
            routing_mode="always_strong",
            max_steps=6,
            max_llm_calls=3,
        )
        assert res_llm.final is not None
        assert res_llm.final.status == "failed"
        assert "max_llm_calls" in (res_llm.final.error or "")
        assert len(res_llm.llm_calls) == 3

    async def test_hallucinated_citation_triggers_retry_then_succeeds(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(id="s1", name="search_policy", arguments={"query": "prazo"})
                    ],
                ),
                LLMResponse(model="small-m", content="Segundo CDC-art99, você tem direito."),
                LLMResponse(model="small-m", content="Segundo CDC-art49, o prazo é de 7 dias."),
            ]
        )

        async def rag_ok(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok", "hits": [{"chunk_id": "CDC-art49", "text": "Art. 49..."}]}

        engine = PolicyEngine(
            llm,
            ScriptedTools(rag_ok),
            _sample_tools(),
            small_model="small-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": "Qual meu direito?"}],
            routing_mode="always_small",
        )
        assert state.final is not None
        assert state.final.status == "ok"
        assert state.final.citations == ["CDC-art49"]
        assert state.retries_small == 1
        verifier_msgs = [
            m for m in state.messages if m.get("role") == "user" and m.get("name") == "verifier"
        ]
        assert len(verifier_msgs) == 1
        assert "CDC-art49" in verifier_msgs[0]["content"]

    async def test_schema_block_retries_and_tool_unavailable_fails(self) -> None:
        # Schema error on tool call -> guard blocks -> agent fixes args -> ok
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[ToolCall(id="b1", name="run_readonly_sql", arguments={})],
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="b2",
                            name="run_readonly_sql",
                            arguments={"query": "SELECT 1"},
                        )
                    ],
                ),
                LLMResponse(model="small-m", content="Resultado: 1."),
            ]
        )

        async def ok_sql(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok", "columns": ["1"], "rows": [[1]], "row_count": 1}

        tools = ScriptedTools(ok_sql)
        engine = PolicyEngine(
            llm,
            tools,
            _sample_tools(),
            small_model="small-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": "Oi"}],
            routing_mode="always_small",
        )
        assert state.final is not None and state.final.status == "ok"
        assert len(state.guard_blocks) == 1 and state.guard_blocks[0].rule == "schema"
        assert state.retries_small == 1
        assert len(tools.invocations) == 1

        # tool_unavailable -> immediate fail without retry
        llm_unavail = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="u1",
                            name="run_readonly_sql",
                            arguments={"query": "SELECT 1"},
                        )
                    ],
                )
            ]
        )

        async def unavail_sql(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "tool_unavailable", "error": "sql: crashed"}

        engine_unavail = PolicyEngine(
            llm_unavail,
            ScriptedTools(unavail_sql),
            _sample_tools(),
            small_model="small-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state_unavail = await engine_unavail.run_turn(
            [{"role": "user", "content": "Oi"}],
            routing_mode="adaptive",
        )
        assert state_unavail.final is not None
        assert state_unavail.final.status == "failed"
        assert "tool_unavailable" in (state_unavail.final.error or "")

    async def test_empty_sql_for_order_id_retries_once_without_loop(self) -> None:
        oid = "47770eb9100c2d0c44946d9cf07ec65d"
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="q1",
                            name="run_readonly_sql",
                            arguments={"query": f"SELECT * FROM orders WHERE order_id = '{oid}'"},
                        )
                    ],
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="q2",
                            name="run_readonly_sql",
                            arguments={"query": f"SELECT * FROM orders WHERE order_id = '{oid}'"},
                        )
                    ],
                ),
                LLMResponse(model="small-m", content="Pedido não encontrado."),
            ]
        )

        async def empty_sql(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok", "columns": ["order_id"], "rows": [], "row_count": 0}

        engine = PolicyEngine(
            llm,
            ScriptedTools(empty_sql),
            _sample_tools(),
            small_model="small-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=lambda _r: None,
        )
        state = await engine.run_turn(
            [{"role": "user", "content": f"Qual o status do pedido {oid}?"}],
            routing_mode="adaptive",
        )
        assert state.final is not None and state.final.status == "ok"
        assert state.retries_small == 1
        assert state.steps == 2


class TestThinkTagStripping:
    def test_strip_think_tags_variants(self) -> None:
        assert _strip_think_tags(None) is None
        assert _strip_think_tags("Plain answer.") == "Plain answer."
        assert (
            _strip_think_tags("<think>secret reasoning</think>\nFinal answer.")
            == "Final answer."
        )
        assert (
            _strip_think_tags("stray reasoning without opening tag</think>\nClean reply.")
            == "Clean reply."
        )
        assert _strip_think_tags("<think>unclosed reasoning") == ""

    async def test_ollama_client_strips_stray_think_prefix(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Let me think silently...</think>\nYour order #W123 is pending.",
                    },
                    "prompt_eval_count": 40,
                    "eval_count": 15,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OllamaLLMClient(base_url="http://localhost:11434", client=http_client)
            resp = await client.complete([{"role": "user", "content": "status?"}], model="qwen3:4b")

        assert resp.content == "Your order #W123 is pending."
        assert "</think>" not in (resp.content or "")


class TestPolicyEngineExternalDeferral:
    async def test_defer_pauses_after_guard_and_resumes_without_rerouting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core import policy_engine as pe_mod

        route_calls = 0
        orig_route = pe_mod.route_turn

        def counting_route(*args: Any, **kwargs: Any) -> Any:
            nonlocal route_calls
            route_calls += 1
            return orig_route(*args, **kwargs)

        monkeypatch.setattr(pe_mod, "route_turn", counting_route)

        written: list[TraceRecord] = []
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(
                            id="ext_1",
                            name="run_readonly_sql",
                            arguments={"query": "SELECT 1"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                ),
                LLMResponse(
                    model="small-m",
                    content="Done with external result.",
                    usage=TokenUsage(input_tokens=20, output_tokens=8),
                ),
            ]
        )

        async def should_not_run(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError(
                "internal ToolExecutor must not run when defer_tool_execution=True"
            )

        tools = ScriptedTools(should_not_run)
        engine = PolicyEngine(
            llm,
            tools,
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=written.append,
            defer_tool_execution=True,
        )

        paused = await engine.start_external_turn(
            [{"role": "user", "content": "Check my order"}],
            task_id="task_1",
            turn_index=0,
            routing_mode="adaptive",
        )
        assert route_calls == 1
        assert paused.pending_tool_call is not None
        assert paused.pending_tool_call.id == "ext_1"
        assert paused.pending_tool_call.name == "run_readonly_sql"
        assert paused.guard_decision is not None and paused.guard_decision.status == "ok"
        assert paused.final is None
        assert paused.trace is None
        assert written == []
        assert tools.invocations == []

        finished = await engine.resume_external_turn(
            paused,
            paused.pending_tool_call,
            {"status": "ok", "output": "1"},
        )
        assert route_calls == 1  # router did NOT re-run on resume
        assert finished.pending_tool_call is None
        assert finished.final is not None and finished.final.status == "ok"
        assert finished.final.answer == "Done with external result."
        assert finished.steps == 1
        assert finished.tool_calls == ["run_readonly_sql"]
        assert len(written) == 1
        assert written[0].task_id == "task_1"
        assert written[0].steps == 1
        assert written[0].tool_calls == ["run_readonly_sql"]
        assert tools.invocations == []

    async def test_defer_blocks_unconfirmed_write_internally(self) -> None:
        written: list[TraceRecord] = []
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="strong-m",
                    tool_calls=[
                        ToolCall(id="w1", name="cancel_order", arguments={"order_id": "#W999"})
                    ],
                ),
                LLMResponse(
                    model="strong-m",
                    content="Please confirm if you want me to cancel order #W999.",
                ),
            ]
        )
        engine = PolicyEngine(
            llm,
            None,
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=written.append,
            defer_tool_execution=True,
        )
        state = await engine.start_external_turn(
            [{"role": "user", "content": "Cancel my order #W999"}],
            task_id="task_write",
            routing_mode="adaptive",
        )
        assert state.pending_tool_call is None
        assert state.final is not None and state.final.status == "ok"
        assert "confirm" in state.final.answer.lower()
        assert len(state.guard_blocks) == 1
        assert state.guard_blocks[0].rule == "unconfirmed_write"
        assert state.steps == 0
        assert len(written) == 1

    async def test_defer_tool_error_retries_then_escalates_on_resume(self) -> None:
        written: list[TraceRecord] = []
        llm = ScriptedLLM(
            [
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(id="c1", name="run_readonly_sql", arguments={"query": "SELECT 1"})
                    ],
                ),
                LLMResponse(
                    model="small-m",
                    tool_calls=[
                        ToolCall(id="c2", name="run_readonly_sql", arguments={"query": "SELECT 2"})
                    ],
                ),
                LLMResponse(
                    model="strong-m",
                    content="Resolved after escalation.",
                ),
            ]
        )
        engine = PolicyEngine(
            llm,
            None,
            _sample_tools(),
            small_model="small-m",
            strong_model="strong-m",
            trace_builder=_dummy_trace_builder,
            trace_writer=written.append,
            defer_tool_execution=True,
        )
        s1 = await engine.start_external_turn(
            [{"role": "user", "content": "Hello"}],
            task_id="task_esc",
            routing_mode="cascade",
        )
        assert s1.tier == "small"
        assert s1.pending_tool_call is not None and s1.pending_tool_call.id == "c1"

        s2 = await engine.resume_external_turn(
            s1, s1.pending_tool_call, {"status": "error", "error": "Error: bad query 1"}
        )
        assert s2.retries_small == 1
        assert s2.escalated is False
        assert s2.tier == "small"
        assert s2.pending_tool_call is not None and s2.pending_tool_call.id == "c2"

        s3 = await engine.resume_external_turn(
            s2, s2.pending_tool_call, {"status": "error", "error": "Error: bad query 2"}
        )
        assert s3.escalated is True
        assert s3.tier == "strong"
        assert s3.final is not None and s3.final.status == "ok"
        assert s3.final.answer == "Resolved after escalation."
        assert llm.calls[2]["model"] == "strong-m"
        assert len(written) == 1
        assert written[0].escalated is True
        assert written[0].steps == 2
