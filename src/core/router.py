"""Per-turn deterministic rule-based model router (SPEC.md §8)."""

from __future__ import annotations

import random
import re
from typing import Any, get_args

from src import config
from src.schemas import ModelTier, RouteDecision, RouteFeatures, RoutingMode

# --------------------------------------------------------------------------- feature regexes

_HEX32_RE = re.compile(r"\b[0-9a-f]{32}\b", re.IGNORECASE)
_TAU_ORDER_HASH_RE = re.compile(r"(?<!\w)#W\d+\b", re.IGNORECASE)
_TAU_USER_HASH_RE = re.compile(r"(?<!\w)#U\d+\b", re.IGNORECASE)
_ORDER_NUM_RE = re.compile(r"\border[_\s#-]*\d{4,}\b", re.IGNORECASE)

_POLICY_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:cdc|leis?|decretos?|artigos?|direitos?|arrependimento|garantias?|prazos?|"
    r"devolu(?:ção|cao|ções|coes)|trocas?|defeitos?|v[ií]cios?|reembolsos?|cancelamentos?|"
    r"pol[ií]ticas?|polic(?:y|ies)|refunds?|returns?|warrant(?:y|ies)|laws?|consumers?|"
    r"sac|atrasos?|ofertas?|procon)\b"
    r"|"
    r"\bart\.(?=\s*\d|\s|$)"
    r")",
    re.IGNORECASE,
)

_AGGREGATION_RE = re.compile(
    r"(?:"
    r"\b(?:m[eé]dia|total|quant[oa]s|contar|soma|compar\w*|maior|menor|ranking|"
    r"por\s+estado|por\s+categoria|agrupar|taxa|percentual|"
    r"average|sum|count|most|least|group\s+by)\b"
    r"|"
    r"\btop(?=\s)"
    r")",
    re.IGNORECASE,
)

_WRITE_INTENT_RE = re.compile(
    r"\b(?:cancelar|cancele|cancela|estornar|reembolsar|devolver|trocar|alterar|modificar|"
    r"abrir\s+chamado|solicitar\s+reembolso|cancel|modify|change\s+address|exchange|"
    r"return\s+item|submit\s+refund|refund)\b",
    re.IGNORECASE,
)

# Entity extraction patterns (ordered from most specific to most general).
_LAW_CHUNK_RE = re.compile(r"\b(?:CDC|D7962|D6523)-art[0-9]+(?:-[A-Z])?\b")
_LAW_ART_RE = re.compile(r"\bart(?:igo)?\.?\s*[0-9]+(?:-[A-Z])?\b", re.IGNORECASE)
_DATE_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DATE_SLASH_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_MONEY_SYMBOL_RE = re.compile(r"(?:R\$|\$)\s*\d+(?:[.,]\d{1,2})?")
_MONEY_WORD_RE = re.compile(r"\b\d+(?:[.,]\d{1,2})?\s*(?:reais|real|brl|usd)\b", re.IGNORECASE)
_DOUBLE_QUOTED_RE = re.compile(r'(?<!\w)"([^"\n]{2,})"(?!\w)')
_SINGLE_QUOTED_RE = re.compile(r"(?<!\w)'([^'\n]{2,})'(?!\w)")


def _message_text(msg: dict[str, Any]) -> str:
    """Extract plain text from an OpenAI-style chat message."""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    return "" if content is None else str(content)


def _count_distinct_entities(text: str) -> int:
    """Count distinct domain entities in `text` without double-counting overlapping spans."""
    if not text:
        return 0

    occupied_spans: list[tuple[int, int]] = []
    entities: set[str] = set()

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    def _collect(pattern: re.Pattern[str], prefix: str, *, group: int = 0) -> None:
        for match in pattern.finditer(text):
            start, end = match.span()
            if _overlaps(start, end):
                continue
            occupied_spans.append((start, end))
            val = re.sub(r"\s+", " ", match.group(group).strip().lower())
            entities.add(f"{prefix}:{val}")

    _collect(_HEX32_RE, "id")
    _collect(_TAU_ORDER_HASH_RE, "id")
    _collect(_TAU_USER_HASH_RE, "id")
    _collect(_ORDER_NUM_RE, "id")
    _collect(_LAW_CHUNK_RE, "law")
    _collect(_LAW_ART_RE, "law")
    _collect(_DATE_ISO_RE, "date")
    _collect(_DATE_SLASH_RE, "date")
    _collect(_MONEY_SYMBOL_RE, "money")
    _collect(_MONEY_WORD_RE, "money")
    _collect(_DOUBLE_QUOTED_RE, "quoted", group=1)
    _collect(_SINGLE_QUOTED_RE, "quoted", group=1)

    return len(entities)


def extract_features(messages: list[dict[str, Any]]) -> RouteFeatures:
    """Extract deterministic routing features from the latest user turn and prior history."""
    last_user_idx: int | None = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            last_user_idx = idx
            break

    if last_user_idx is None:
        history_len = sum(1 for m in messages if m.get("role") != "system")
        return RouteFeatures(history_len=history_len)

    text = _message_text(messages[last_user_idx])
    history_len = sum(1 for m in messages[:last_user_idx] if m.get("role") != "system")

    has_order_id = bool(
        _HEX32_RE.search(text) or _TAU_ORDER_HASH_RE.search(text) or _ORDER_NUM_RE.search(text)
    )
    policy_keywords = bool(_POLICY_KEYWORDS_RE.search(text))
    needs_aggregation = bool(_AGGREGATION_RE.search(text))
    write_intent = bool(_WRITE_INTENT_RE.search(text))
    n_entities = _count_distinct_entities(text)

    return RouteFeatures(
        has_order_id=has_order_id,
        policy_keywords=policy_keywords,
        n_entities=n_entities,
        needs_aggregation=needs_aggregation,
        write_intent=write_intent,
        history_len=history_len,
    )


def route_turn(
    messages: list[dict[str, Any]],
    mode: RoutingMode,
    *,
    rng: random.Random | None = None,
    random_strong_prob: float = config.RANDOM_STRONG_PROB,
) -> RouteDecision:
    """Decide model tier (`small` | `strong`) for the current turn using `mode`."""
    if mode not in get_args(RoutingMode):
        raise ValueError(f"invalid routing mode {mode!r}; expected one of {get_args(RoutingMode)}")

    features = extract_features(messages)

    if mode == "always_small":
        return RouteDecision(mode=mode, tier="small", features=features, reason="mode:always_small")

    if mode == "always_strong":
        return RouteDecision(
            mode=mode, tier="strong", features=features, reason="mode:always_strong"
        )

    if mode == "cascade":
        return RouteDecision(
            mode=mode, tier="small", features=features, reason="mode:cascade_initial_small"
        )

    if mode == "random":
        if not 0.0 <= random_strong_prob <= 1.0:
            raise ValueError(
                f"random_strong_prob={random_strong_prob!r} must be in [0.0, 1.0]"
            )
        generator = rng if rng is not None else random
        tier: ModelTier = "strong" if generator.random() < random_strong_prob else "small"
        return RouteDecision(
            mode=mode,
            tier=tier,
            features=features,
            reason=f"mode:random_{tier}(p={random_strong_prob})",
        )

    # mode == "adaptive"
    triggers: list[str] = []
    if features.write_intent:
        triggers.append("write_intent")
    if features.has_order_id and features.policy_keywords:
        triggers.append("order_id+policy_keywords")
    if features.policy_keywords and features.needs_aggregation:
        triggers.append("policy_keywords+needs_aggregation")
    if features.n_entities >= 2:
        triggers.append(f"n_entities={features.n_entities}")
    if features.history_len >= 6:
        triggers.append(f"history_len={features.history_len}")

    if triggers:
        return RouteDecision(
            mode=mode,
            tier="strong",
            features=features,
            reason=f"adaptive:strong({','.join(triggers)})",
        )

    return RouteDecision(
        mode=mode,
        tier="small",
        features=features,
        reason="adaptive:simple_turn",
    )
