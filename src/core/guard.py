"""Deterministic pre-tool guard: schema validation and write-confirmation checks (SPEC.md §9)."""

from __future__ import annotations

import math
import re
from typing import Any

from src import config
from src.schemas import GuardDecision, ToolCall, ToolSpec

_ASSISTANT_CONFIRM_RE = re.compile(
    r"\b(?:confirm(?:ar|a)?|deseja\s+prosseguir|posso\s+prosseguir|"
    r"tem\s+certeza|proceed|confirm\s+the)\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_RE = re.compile(
    r"\b(?:sim|confirmo|pode(?:\s+prosseguir)?|prosseguir|ok|de\s+acordo|autorizo|"
    r"yes|confirm(?:ed)?|go\s+ahead|proceed|sure|approved|"
    # Natural English confirmations (Track A / tau2 user simulator).
    r"okay|yeah|yep|absolutely|please\s+do|that['’]?s\s+right|that\s+is\s+right)\b",
    re.IGNORECASE,
)

_NEGATION_OR_HESITATION_RE = re.compile(
    r"\b(?:n[aã]o|no|espera|wait|never\s+mind|stop|don['’]?t|do\s+not)\b",
    re.IGNORECASE,
)


def _message_text(msg: dict[str, Any]) -> str:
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


def is_write_tool(tool_name: str) -> bool:
    """Return True iff `tool_name` starts with any prefix in `config.WRITE_TOOL_PREFIXES`."""
    return tool_name.startswith(config.WRITE_TOOL_PREFIXES)


def _matches_json_type(value: Any, json_type: str) -> bool:
    if json_type == "string":
        return isinstance(value, str)
    if json_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if json_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if json_type == "boolean":
        return isinstance(value, bool)
    if json_type == "array":
        return isinstance(value, list)
    if json_type == "object":
        return isinstance(value, dict)
    if json_type == "null":
        return value is None
    return True


def _enum_contains(enum_values: list[Any], value: Any) -> bool:
    for item in enum_values:
        if isinstance(item, bool) or isinstance(value, bool):
            if type(item) is type(value) and item == value:
                return True
        elif item == value:
            return True
    return False


def _validate_property(key: str, value: Any, prop_schema: dict[str, Any]) -> str | None:
    if "anyOf" in prop_schema or "oneOf" in prop_schema:
        variants = prop_schema.get("anyOf") or prop_schema.get("oneOf") or []
        for variant in variants:
            if isinstance(variant, dict) and _validate_property(key, value, variant) is None:
                return None
        return f"argument '{key}' does not match any allowed schema variant"

    schema_type = prop_schema.get("type")
    if isinstance(schema_type, str):
        if not _matches_json_type(value, schema_type):
            return f"argument '{key}' expected type '{schema_type}', got {type(value).__name__}"
    elif isinstance(schema_type, list):
        if not any(_matches_json_type(value, t) for t in schema_type):
            return (
                f"argument '{key}' expected one of types {schema_type}, "
                f"got {type(value).__name__}"
            )

    if "enum" in prop_schema and not _enum_contains(prop_schema["enum"], value):
        return f"argument '{key}'={value!r} must be one of {prop_schema['enum']!r}"

    if (
        "minimum" in prop_schema
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value < prop_schema["minimum"]
    ):
        return f"argument '{key}'={value!r} is less than minimum {prop_schema['minimum']!r}"

    if (
        "maximum" in prop_schema
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value > prop_schema["maximum"]
    ):
        return f"argument '{key}'={value!r} exceeds maximum {prop_schema['maximum']!r}"

    if "minLength" in prop_schema and isinstance(value, str):
        if len(value) < prop_schema["minLength"]:
            return (
                f"argument '{key}' length {len(value)} is less than "
                f"minLength {prop_schema['minLength']}"
            )

    return None


def validate_arguments(tool_call: ToolCall, tool_spec: ToolSpec | None) -> str | None:
    """Validate `tool_call` against `tool_spec.input_schema`; return error string or None."""
    if tool_spec is None:
        return f"unknown tool: {tool_call.name}"

    schema = tool_spec.input_schema or {}
    args = tool_call.arguments
    if not isinstance(args, dict):
        return f"arguments for '{tool_call.name}' must be an object"

    required = schema.get("required") or []
    missing = [field for field in required if field not in args]
    if missing:
        return f"missing required argument(s) for '{tool_call.name}': {', '.join(missing)}"

    properties: dict[str, Any] = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        extra = [key for key in args if key not in properties]
        if extra:
            return f"unexpected argument(s) for '{tool_call.name}': {', '.join(extra)}"

    for key, value in args.items():
        prop_schema = properties.get(key)
        if not isinstance(prop_schema, dict):
            continue
        err = _validate_property(key, value, prop_schema)
        if err is not None:
            return err

    return None


def has_explicit_user_confirmation(messages: list[dict[str, Any]]) -> bool:
    """Return True iff an assistant confirmation prompt is immediately followed by an unambiguous
    affirmative user reply (skipping `system`/`tool` messages) with no negation/hesitation words.
    """
    conv = [
        m
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("name") != "verifier"
    ]
    last_user_idx: int | None = None
    for idx in range(len(conv) - 1, -1, -1):
        if conv[idx].get("role") == "user":
            last_user_idx = idx
            break

    if last_user_idx is None or last_user_idx == 0:
        return False

    prev_msg = conv[last_user_idx - 1]
    if prev_msg.get("role") != "assistant":
        return False

    assistant_text = _message_text(prev_msg).strip()
    if not assistant_text:
        return False
    if "?" not in assistant_text and not _ASSISTANT_CONFIRM_RE.search(assistant_text):
        return False

    user_text = _message_text(conv[last_user_idx]).strip()
    if not user_text:
        return False
    if _NEGATION_OR_HESITATION_RE.search(user_text):
        return False
    return bool(_AFFIRMATIVE_RE.search(user_text))


def pre_tool_guard(
    tool_call: ToolCall,
    messages: list[dict[str, Any]],
    tool_specs: dict[str, ToolSpec],
) -> GuardDecision:
    """Run deterministic schema and write-confirmation checks before executing `tool_call`."""
    schema_err = validate_arguments(tool_call, tool_specs.get(tool_call.name))
    if schema_err is not None:
        return GuardDecision(
            status="blocked",
            tool_name=tool_call.name,
            rule="schema",
            reason=schema_err,
        )

    if is_write_tool(tool_call.name) and not has_explicit_user_confirmation(messages):
        return GuardDecision(
            status="blocked",
            tool_name=tool_call.name,
            rule="unconfirmed_write",
            reason=(
                f"Write tool '{tool_call.name}' requires explicit customer confirmation. "
                "Summarize the action and details for the customer and ask them to confirm "
                "before invoking this tool."
            ),
        )

    return GuardDecision(status="ok", tool_name=tool_call.name)
