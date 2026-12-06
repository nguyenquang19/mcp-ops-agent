"""Unit tests for src/core/guard.py (SPEC.md §9)."""

from __future__ import annotations

import pytest

from src.core.guard import (
    has_explicit_user_confirmation,
    is_write_tool,
    pre_tool_guard,
    validate_arguments,
)
from src.schemas import ToolCall, ToolSpec


def _sql_spec() -> ToolSpec:
    return ToolSpec(
        name="run_readonly_sql",
        description="Run SQL",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )


def _cancel_spec() -> ToolSpec:
    return ToolSpec(
        name="cancel_order",
        description="Cancel order",
        input_schema={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "minLength": 3},
                "reason": {"type": "string", "enum": ["customer_request", "delay"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 10},
                "fee": {"type": "number", "minimum": 0.0},
                "notify": {"type": "boolean"},
                "tags": {"type": "array"},
                "meta": {"type": "object"},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["order_id", "reason"],
            "additionalProperties": False,
        },
    )


class TestIsWriteTool:
    @pytest.mark.parametrize(
        "name",
        [
            "cancel_pending_order",
            "modify_pending_order_address",
            "return_delivered_order_items",
            "exchange_delivered_order_items",
            "submit_refund_ticket",
        ],
    )
    def test_write_prefixes_match(self, name: str) -> None:
        assert is_write_tool(name) is True

    @pytest.mark.parametrize(
        "name",
        ["run_readonly_sql", "search_policy", "get_order_details", "find_user_id_by_email"],
    )
    def test_read_tools_do_not_match(self, name: str) -> None:
        assert is_write_tool(name) is False


class TestValidateArguments:
    def test_unknown_tool(self) -> None:
        err = validate_arguments(ToolCall(id="1", name="nope", arguments={}), None)
        assert err is not None and "unknown tool" in err

    def test_missing_required_and_additional_properties(self) -> None:
        spec = _sql_spec()
        assert "missing required" in (
            validate_arguments(ToolCall(id="1", name="run_readonly_sql", arguments={}), spec) or ""
        )
        assert "unexpected argument" in (
            validate_arguments(
                ToolCall(id="1", name="run_readonly_sql", arguments={"query": "SELECT 1", "x": 2}),
                spec,
            )
            or ""
        )
        assert (
            validate_arguments(
                ToolCall(id="1", name="run_readonly_sql", arguments={"query": "SELECT 1"}),
                spec,
            )
            is None
        )

    def test_primitive_types_and_constraints(self) -> None:
        spec = _cancel_spec()
        base = {"order_id": "#W123", "reason": "customer_request"}
        assert (
            validate_arguments(ToolCall(id="1", name="cancel_order", arguments=base), spec)
            is None
        )

        # bool is NOT integer or number in JSON Schema
        assert (
            validate_arguments(
                ToolCall(id="1", name="cancel_order", arguments={**base, "count": True}), spec
            )
            is not None
        )
        assert (
            validate_arguments(
                ToolCall(id="1", name="cancel_order", arguments={**base, "fee": False}), spec
            )
            is not None
        )
        # float is not integer
        assert (
            validate_arguments(
                ToolCall(id="1", name="cancel_order", arguments={**base, "count": 1.5}), spec
            )
            is not None
        )
        # minimum / maximum / minLength / enum
        assert (
            validate_arguments(
                ToolCall(id="1", name="cancel_order", arguments={**base, "count": 0}), spec
            )
            is not None
        )
        assert (
            validate_arguments(
                ToolCall(id="1", name="cancel_order", arguments={**base, "count": 11}), spec
            )
            is not None
        )
        assert (
            validate_arguments(
                ToolCall(
                    id="1", name="cancel_order", arguments={"order_id": "x", "reason": "delay"}
                ),
                spec,
            )
            is not None
        )
        assert (
            validate_arguments(
                ToolCall(
                    id="1", name="cancel_order", arguments={"order_id": "#W1", "reason": "bad"}
                ),
                spec,
            )
            is not None
        )
        # valid optional types including anyOf null
        ok_args = {
            **base,
            "count": 2,
            "fee": 10.5,
            "notify": True,
            "tags": ["a"],
            "meta": {"k": "v"},
            "note": None,
        }
        assert (
            validate_arguments(ToolCall(id="1", name="cancel_order", arguments=ok_args), spec)
            is None
        )


class TestExplicitUserConfirmation:
    def test_valid_pt_and_en_confirmations(self) -> None:
        msgs_pt = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Quero cancelar o pedido #W123"},
            {
                "role": "assistant",
                "content": "Vou cancelar o pedido #W123 no valor de R$ 100. Deseja prosseguir?",
            },
            {"role": "tool", "content": "{}"},
            {"role": "user", "content": "Sim, confirmo"},
        ]
        assert has_explicit_user_confirmation(msgs_pt) is True

        msgs_en = [
            {"role": "user", "content": "Cancel #W123"},
            {"role": "assistant", "content": "Please confirm the cancellation of order #W123."},
            {"role": "user", "content": "Yes, go ahead"},
        ]
        assert has_explicit_user_confirmation(msgs_en) is True

    @pytest.mark.parametrize(
        "reply",
        [
            "sim, mas não quero cancelar",
            "nao",
            "não",
            "no, please stop",
            "yes, wait a second",
            "ok, espera um pouco",
            "never mind",
            "don't cancel it",
            "do not proceed",
            "talvez depois",
        ],
    )
    def test_negation_hesitation_or_non_affirmative_rejected(self, reply: str) -> None:
        msgs = [
            {"role": "user", "content": "Quero cancelar"},
            {"role": "assistant", "content": "Deseja confirmar o cancelamento?"},
            {"role": "user", "content": reply},
        ]
        assert has_explicit_user_confirmation(msgs) is False

    def test_missing_assistant_question_rejected(self) -> None:
        msgs = [
            {"role": "user", "content": "Quero cancelar o pedido #W123, sim confirmo"},
        ]
        assert has_explicit_user_confirmation(msgs) is False

        msgs_no_q = [
            {"role": "user", "content": "Oi"},
            {"role": "assistant", "content": "Entendi o seu pedido."},
            {"role": "user", "content": "Sim, pode cancelar"},
        ]
        assert has_explicit_user_confirmation(msgs_no_q) is False

    def test_stale_confirmation_from_earlier_turn_rejected(self) -> None:
        msgs = [
            {"role": "user", "content": "Cancelar #W1"},
            {"role": "assistant", "content": "Confirma o cancelamento de #W1?"},
            {"role": "user", "content": "Sim, confirmo"},
            {"role": "assistant", "content": "Cancelado!"},
            {"role": "user", "content": "Agora troque o pedido #W2"},
        ]
        assert has_explicit_user_confirmation(msgs) is False

    def test_verifier_feedback_messages_ignored_for_confirmation(self) -> None:
        msgs = [
            {"role": "user", "content": "Cancelar #W1"},
            {"role": "assistant", "content": "Confirma o cancelamento de #W1?"},
            {"role": "user", "name": "verifier", "content": "[Verifier feedback] yes confirm ok"},
        ]
        assert has_explicit_user_confirmation(msgs) is False

        msgs_with_real_confirm = [
            {"role": "user", "content": "Cancelar #W1"},
            {"role": "assistant", "content": "Confirma o cancelamento de #W1?"},
            {"role": "user", "content": "Sim, confirmo"},
            {"role": "user", "name": "verifier", "content": "[Verifier feedback] Retry."},
        ]
        assert has_explicit_user_confirmation(msgs_with_real_confirm) is True


class TestPreToolGuard:
    def test_schema_checked_before_unconfirmed_write(self) -> None:
        specs = {"cancel_order": _cancel_spec(), "run_readonly_sql": _sql_spec()}
        # Missing required arg on write tool -> rule="schema", NOT unconfirmed_write
        dec = pre_tool_guard(
            ToolCall(id="1", name="cancel_order", arguments={}),
            [{"role": "user", "content": "cancel"}],
            specs,
        )
        assert dec.status == "blocked"
        assert dec.rule == "schema"

    def test_unconfirmed_write_blocked_and_confirmed_allowed(self) -> None:
        specs = {"cancel_order": _cancel_spec(), "run_readonly_sql": _sql_spec()}
        tc = ToolCall(
            id="1",
            name="cancel_order",
            arguments={"order_id": "#W123", "reason": "customer_request"},
        )
        blocked = pre_tool_guard(tc, [{"role": "user", "content": "Cancel #W123"}], specs)
        assert blocked.status == "blocked"
        assert blocked.rule == "unconfirmed_write"

        confirmed_msgs = [
            {"role": "user", "content": "Cancel #W123"},
            {"role": "assistant", "content": "Confirm cancellation of #W123?"},
            {"role": "user", "content": "Confirmed, proceed"},
        ]
        allowed = pre_tool_guard(tc, confirmed_msgs, specs)
        assert allowed.status == "ok"

    def test_read_tool_allowed_without_confirmation(self) -> None:
        specs = {"run_readonly_sql": _sql_spec()}
        dec = pre_tool_guard(
            ToolCall(id="1", name="run_readonly_sql", arguments={"query": "SELECT 1"}),
            [{"role": "user", "content": "hi"}],
            specs,
        )
        assert dec.status == "ok"
