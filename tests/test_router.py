"""Unit tests for src/core/router.py (SPEC.md §8)."""

from __future__ import annotations

import random

import pytest

from src.core.router import extract_features, route_turn


class TestExtractFeatures:
    def test_empty_and_no_user_messages(self) -> None:
        f_empty = extract_features([])
        assert f_empty.has_order_id is False
        assert f_empty.policy_keywords is False
        assert f_empty.needs_aggregation is False
        assert f_empty.write_intent is False
        assert f_empty.n_entities == 0
        assert f_empty.history_len == 0

        f_sys = extract_features(
            [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "hi"}]
        )
        assert f_sys.history_len == 1
        assert f_sys.has_order_id is False

    @pytest.mark.parametrize(
        "text",
        [
            "Cadê o pedido 47770eb9100c2d0c44946d9cf07ec65d?",
            "Status of order 47770EB9100C2D0C44946D9CF07EC65D",
            "Check order #W1234567 please",
            "Can you check order 12345?",
            "Verify order_98765 and order#4321",
        ],
    )
    def test_has_order_id_positive(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).has_order_id is True

    @pytest.mark.parametrize(
        "text",
        [
            "Quero saber sobre pedidos em geral",
            "Order 123 is too short",
            "Hex abcdef123456 is not 32 chars",
        ],
    )
    def test_has_order_id_negative(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).has_order_id is False

    @pytest.mark.parametrize(
        "text",
        [
            "Qual o meu direito segundo o CDC?",
            "O art. 49 dá arrependimento de 7 dias?",
            "Qual a lei e decreto para devolução?",
            "Produto com defeito e vício oculto na garantia",
            "Quero saber o prazo de reembolso e troca",
            "Política de cancelamento e oferta no SAC do Procon",
            "What is your return policy and refund warranty under consumer law?",
            "Teve atraso na entrega",
        ],
    )
    def test_policy_keywords_positive(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).policy_keywords is True

    @pytest.mark.parametrize(
        "text",
        [
            "Comprei um casaco azul bonito",
            "There is a flaw in the paint",
            "Quero ver o status da entrega",
        ],
    )
    def test_policy_keywords_negative(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).policy_keywords is False

    @pytest.mark.parametrize(
        "text",
        [
            "Qual a média de atraso por estado?",
            "Quantos pedidos foram entregues no total?",
            "Compare a soma por categoria",
            "Mostre o top 5 vendedores com maior taxa percentual",
            "Average order value and count group by status",
        ],
    )
    def test_needs_aggregation_positive(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).needs_aggregation is True

    def test_needs_aggregation_negative(self) -> None:
        features = extract_features([{"role": "user", "content": "Comprei um laptop novo"}])
        assert features.needs_aggregation is False

    @pytest.mark.parametrize(
        "text",
        [
            "Quero cancelar meu pedido",
            "Cancele a compra por favor",
            "Posso devolver ou trocar esse item?",
            "Quero alterar o endereço e solicitar reembolso",
            "Quero abrir chamado para estornar",
            "Please cancel and refund my order",
            "I want to modify and change address or exchange",
            "Can I return item or submit refund?",
        ],
    )
    def test_write_intent_positive(self, text: str) -> None:
        assert extract_features([{"role": "user", "content": text}]).write_intent is True

    def test_cancelamento_is_policy_not_write_intent(self) -> None:
        f = extract_features([{"role": "user", "content": "Qual a política de cancelamento?"}])
        assert f.policy_keywords is True
        assert f.write_intent is False

    def test_n_entities_and_dedup(self) -> None:
        msg = (
            "Pedido 47770eb9100c2d0c44946d9cf07ec65d e cliente "
            "47770eb9100c2d0c44946d9cf07ec65d, data 2018-10-17, "
            'valor R$ 199,90, produto "Fone Bluetooth", CDC-art49 e CDC-art49'
        )
        f = extract_features([{"role": "user", "content": msg}])
        # Distinct: 1 hex id + 1 date + 1 money + 1 quoted + 1 law = 5
        assert f.n_entities == 5

    def test_history_len_excludes_system_and_counts_prior_turns(self) -> None:
        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "Olá"},
            {"role": "assistant", "content": "Oi"},
            {"role": "tool", "content": "{}"},
            {"role": "user", "content": "Qual o status?"},
        ]
        f = extract_features(messages)
        assert f.history_len == 3


class TestRouteTurn:
    def test_always_small_and_always_strong_and_cascade(self) -> None:
        msgs = [{"role": "user", "content": "Quero cancelar o pedido #W1234 e pedir reembolso"}]
        d_small = route_turn(msgs, "always_small")
        assert d_small.tier == "small"
        assert d_small.reason

        d_strong = route_turn(msgs, "always_strong")
        assert d_strong.tier == "strong"
        assert d_strong.reason

        d_cascade = route_turn(msgs, "cascade")
        assert d_cascade.tier == "small"
        assert d_cascade.reason

    def test_random_mode_deterministic_with_rng(self) -> None:
        msgs = [{"role": "user", "content": "Oi"}]
        d1 = route_turn(msgs, "random", rng=random.Random(42), random_strong_prob=0.5)
        d2 = route_turn(msgs, "random", rng=random.Random(42), random_strong_prob=0.5)
        assert d1.tier == d2.tier
        assert d1.reason == d2.reason

        assert route_turn(msgs, "random", random_strong_prob=1.0).tier == "strong"
        assert route_turn(msgs, "random", random_strong_prob=0.0).tier == "small"

    def test_adaptive_routing_triggers(self) -> None:
        # Simple query -> small
        simple = route_turn(
            [{"role": "user", "content": "Qual o status do pedido #W1234?"}], "adaptive"
        )
        assert simple.tier == "small"
        assert simple.reason == "adaptive:simple_turn"

        # 1. write_intent -> strong
        write_dec = route_turn(
            [{"role": "user", "content": "Quero cancelar meu pedido"}], "adaptive"
        )
        assert write_dec.tier == "strong"
        assert "write_intent" in (write_dec.reason or "")

        # 2. has_order_id + policy_keywords -> strong
        oid_pol = route_turn(
            [{"role": "user", "content": "Pedido #W1234 atrasou, qual meu direito pelo CDC?"}],
            "adaptive",
        )
        assert oid_pol.tier == "strong"
        assert "order_id+policy_keywords" in (oid_pol.reason or "")

        # 3. policy_keywords + needs_aggregation -> strong
        pol_agg = route_turn(
            [{"role": "user", "content": "Qual a média do prazo de devolução por categoria?"}],
            "adaptive",
        )
        assert pol_agg.tier == "strong"
        assert "policy_keywords+needs_aggregation" in (pol_agg.reason or "")

        # 4. n_entities >= 2 -> strong
        multi_ent = route_turn(
            [{"role": "user", "content": "Compare 'Produto A' e 'Produto B'"}],
            "adaptive",
        )
        assert multi_ent.tier == "strong"
        assert "n_entities=2" in (multi_ent.reason or "")

        # 5. history_len >= 6 -> strong
        long_msgs = [{"role": "user", "content": f"msg {i}"} for i in range(6)]
        long_msgs.append({"role": "user", "content": "ok"})
        long_dec = route_turn(long_msgs, "adaptive")
        assert long_dec.tier == "strong"
        assert "history_len=6" in (long_dec.reason or "")

    def test_invalid_mode_and_prob_raise(self) -> None:
        with pytest.raises(ValueError):
            route_turn([{"role": "user", "content": "hi"}], "unknown_mode")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            route_turn([{"role": "user", "content": "hi"}], "random", random_strong_prob=1.5)
