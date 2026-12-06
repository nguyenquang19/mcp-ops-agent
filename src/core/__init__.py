"""Core Policy Engine package (router, guard, verifier, policy_engine)."""

from __future__ import annotations

from src.core.guard import (
    has_explicit_user_confirmation,
    is_write_tool,
    pre_tool_guard,
    validate_arguments,
)
from src.core.policy_engine import (
    TRACK_B_SYSTEM_PROMPT,
    LLMClient,
    OllamaLLMClient,
    PolicyEngine,
    ToolExecutor,
    resolve_model,
)
from src.core.router import extract_features, route_turn
from src.core.verifier import (
    extract_citations_from_text,
    verify_final_answer,
    verify_tool_result,
)

__all__ = [
    "LLMClient",
    "OllamaLLMClient",
    "PolicyEngine",
    "TRACK_B_SYSTEM_PROMPT",
    "ToolExecutor",
    "extract_citations_from_text",
    "extract_features",
    "has_explicit_user_confirmation",
    "is_write_tool",
    "pre_tool_guard",
    "resolve_model",
    "route_turn",
    "validate_arguments",
    "verify_final_answer",
    "verify_tool_result",
]
