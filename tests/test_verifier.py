"""Unit tests for src/core/verifier.py (SPEC.md §10)."""

from __future__ import annotations

from src.core.verifier import (
    extract_citations_from_text,
    verify_final_answer,
    verify_tool_result,
)
from src.schemas import (
    RouteDecision,
    RouteFeatures,
    State,
    ToolCall,
)


def _state(**kwargs) -> State:
    defaults = {
        "track": "B",
        "task_id": "t1",
        "routing_mode": "adaptive",
        "tier": "small",
    }
    defaults.update(kwargs)
    return State(**defaults)


class TestExtractCitations:
    def test_preserves_order_and_deduplicates(self) -> None:
        text = (
            "Segundo o CDC-art49 e o D7962-art5, além de CDC-art54-A (e novamente CDC-art49), "
            "e D6523-art4. Inválidos: cdc-art49, CDC-art49a, LEI-art1."
        )
        assert extract_citations_from_text(text) == [
            "CDC-art49",
            "D7962-art5",
            "CDC-art54-A",
            "D6523-art4",
        ]


class TestVerifyToolResult:
    def test_tool_unavailable_fails_immediately(self) -> None:
        verdict = verify_tool_result(
            _state(),
            "run_readonly_sql",
            {"status": "tool_unavailable", "error": "sql server crashed"},
        )
        assert verdict.action == "fail"
        assert "tool_unavailable" in verdict.reasons[0]

    def test_error_retry_escalate_fail_budgets(self) -> None:
        err_res = {"status": "error", "error": "no such column: x"}

        # small, retries_small=0 -> retry
        assert (
            verify_tool_result(
                _state(retries_small=0), "run_readonly_sql", err_res
            ).action
            == "retry"
        )
        # small, retries_small=1, adaptive -> escalate
        assert (
            verify_tool_result(
                _state(retries_small=1, routing_mode="adaptive"), "run_readonly_sql", err_res
            ).action
            == "escalate"
        )
        # small, retries_small=1, cascade -> escalate
        assert (
            verify_tool_result(
                _state(retries_small=1, routing_mode="cascade"), "run_readonly_sql", err_res
            ).action
            == "escalate"
        )
        # small, retries_small=1, always_small -> fail
        assert (
            verify_tool_result(
                _state(retries_small=1, routing_mode="always_small"), "run_readonly_sql", err_res
            ).action
            == "fail"
        )
        # strong, retries_strong=0 -> retry; retries_strong=1 -> fail
        assert (
            verify_tool_result(
                _state(tier="strong", retries_strong=0), "run_readonly_sql", err_res
            ).action
            == "retry"
        )
        assert (
            verify_tool_result(
                _state(tier="strong", retries_strong=1), "run_readonly_sql", err_res
            ).action
            == "fail"
        )

    def test_blocked_and_timeout_trigger_retry(self) -> None:
        assert (
            verify_tool_result(
                _state(), "run_readonly_sql", {"status": "blocked", "error": "realtime"}
            ).action
            == "retry"
        )
        assert (
            verify_tool_result(
                _state(), "run_readonly_sql", {"status": "timeout", "error": "exceeded 3s"}
            ).action
            == "retry"
        )

    def test_empty_sql_for_order_id_triggers_once(self) -> None:
        route = RouteDecision(
            mode="adaptive",
            tier="small",
            features=RouteFeatures(has_order_id=True),
        )
        tc_filter = ToolCall(
            id="1",
            name="run_readonly_sql",
            arguments={"query": "SELECT * FROM orders WHERE order_id = 'abc'"},
        )
        empty_res = {"status": "ok", "columns": ["order_id"], "rows": [], "row_count": 0}

        # First time -> retry
        v1 = verify_tool_result(
            _state(route=route, pending_tool_call=tc_filter), "run_readonly_sql", empty_res
        )
        assert v1.action == "retry"
        assert v1.reasons == ["empty_sql_result_for_order_id"]

        # Second time (already in verifier_actions) -> ok
        v2 = verify_tool_result(
            _state(route=route, pending_tool_call=tc_filter, verifier_actions=[v1]),
            "run_readonly_sql",
            empty_res,
        )
        assert v2.action == "ok"

        # Query NOT filtering on order_id -> ok
        tc_no_filter = ToolCall(
            id="2",
            name="run_readonly_sql",
            arguments={"query": "SELECT * FROM orders WHERE order_status = 'canceled'"},
        )
        v3 = verify_tool_result(
            _state(route=route, pending_tool_call=tc_no_filter), "run_readonly_sql", empty_res
        )
        assert v3.action == "ok"


class TestVerifyFinalAnswer:
    def test_parse_error_immediate_escalate_on_small_adaptive_or_cascade(self) -> None:
        for mode in ("adaptive", "cascade"):
            v = verify_final_answer(
                _state(routing_mode=mode, tier="small", retries_small=0, parse_error="bad json"),
                "",
                [],
            )
            assert v.action == "escalate"

        # always_small does NOT escalate, follows retry -> fail
        v_small = verify_final_answer(
            _state(
                routing_mode="always_small",
                tier="small",
                retries_small=0,
                parse_error="bad json",
            ),
            "",
            [],
        )
        assert v_small.action == "retry"

    def test_empty_answer_rejected(self) -> None:
        v = verify_final_answer(_state(), "   \n ", [])
        assert v.action == "retry"
        assert v.reasons == ["empty_final_answer"]

    def test_citation_compliance(self) -> None:
        rag_hit_state = _state(
            tool_calls=["search_policy"],
            tool_results=[
                {
                    "status": "ok",
                    "hits": [{"chunk_id": "CDC-art49"}, {"chunk_id": "D7962-art5"}],
                }
            ],
        )
        # Missing citations after search_policy
        v_missing = verify_final_answer(rag_hit_state, "Você tem 7 dias para desistir.", [])
        assert v_missing.action == "retry"
        assert v_missing.reasons == ["missing_citations_after_search_policy"]

        # Hallucinated citation
        v_hallucinated = verify_final_answer(
            rag_hit_state, "Veja CDC-art18.", ["CDC-art18"]
        )
        assert v_hallucinated.action == "retry"
        assert v_hallucinated.reasons == ["hallucinated_citation:CDC-art18"]

        # Valid citation
        v_ok = verify_final_answer(
            rag_hit_state, "Conforme CDC-art49, o prazo é 7 dias.", ["CDC-art49"]
        )
        assert v_ok.action == "ok"

        # Hallucinated citation even when search_policy was never called
        v_no_rag = verify_final_answer(_state(), "Conforme CDC-art49.", ["CDC-art49"])
        assert v_no_rag.action == "retry"
        assert v_no_rag.reasons == ["hallucinated_citation:CDC-art49"]
