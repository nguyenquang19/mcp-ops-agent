"""Deterministic post-tool and final-answer verifier (SPEC.md §10)."""

from __future__ import annotations

import re
from typing import Any

from src import config
from src.schemas import State, VerifierVerdict

# Matches CHUNK_ID_PATTERN (`^(CDC|D7962|D6523)-art[0-9]+(-[A-Z])?$`) inside free text.
_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:CDC|D7962|D6523)-art[0-9]+(?:-[A-Z])?(?![A-Za-z0-9_-])"
)

_ORDER_ID_FILTER_RE = re.compile(
    r"(?:\bwhere\b[\s\S]*\border_id\b|\border_id\s*(?:=|in\b|like\b))",
    re.IGNORECASE,
)


def extract_citations_from_text(text: str) -> list[str]:
    """Extract unique `chunk_id` citations from `text` in order of first appearance."""
    if not text:
        return []
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_RE.finditer(text):
        cid = match.group(0)
        if cid not in seen:
            seen.add(cid)
            citations.append(cid)
    return citations


def _retry_or_escalate(state: State, reason: str) -> VerifierVerdict:
    if state.tier == "small":
        if state.retries_small < config.RETRY_SMALL:
            return VerifierVerdict(action="retry", reasons=[reason])
        if state.routing_mode in {"adaptive", "cascade"}:
            return VerifierVerdict(action="escalate", reasons=[reason])
        return VerifierVerdict(action="fail", reasons=[reason])

    if state.retries_strong < config.RETRY_STRONG:
        return VerifierVerdict(action="retry", reasons=[reason])
    return VerifierVerdict(action="fail", reasons=[reason])


def _query_filters_on_order_id(state: State) -> bool:
    tc = state.pending_tool_call
    if tc is None or tc.name != "run_readonly_sql":
        return True
    query = tc.arguments.get("query")
    if not isinstance(query, str):
        return False
    return bool(_ORDER_ID_FILTER_RE.search(query))


def _already_retried_empty_sql(state: State) -> bool:
    return any(
        "empty_sql_result_for_order_id" in reason
        for verdict in state.verifier_actions
        for reason in verdict.reasons
    )


def verify_tool_result(
    state: State,
    latest_tool_name: str,
    latest_result: dict[str, Any],
) -> VerifierVerdict:
    """Verify the most recent tool execution result against reliability rules."""
    status = latest_result.get("status")

    if status == "tool_unavailable":
        err = latest_result.get("error") or "tool unavailable"
        return VerifierVerdict(action="fail", reasons=[f"tool_unavailable: {err}"])

    if status in {"error", "blocked", "timeout"}:
        err = latest_result.get("error") or str(status)
        return _retry_or_escalate(state, f"tool_{status}:{latest_tool_name}:{err}")

    if (
        latest_tool_name == "run_readonly_sql"
        and status == "ok"
        and latest_result.get("row_count") == 0
        and state.route is not None
        and state.route.features.has_order_id
        and _query_filters_on_order_id(state)
        and not _already_retried_empty_sql(state)
    ):
        return _retry_or_escalate(state, "empty_sql_result_for_order_id")

    return VerifierVerdict(action="ok")


def collect_search_policy_chunk_ids(state: State) -> set[str]:
    """Return all unique `chunk_id` values returned by `search_policy` in `state.tool_results`."""
    returned: set[str] = set()
    use_tool_names = len(state.tool_calls) == len(state.tool_results)
    for idx, result in enumerate(state.tool_results):
        if use_tool_names and state.tool_calls[idx] != "search_policy":
            continue
        if result.get("status") != "ok":
            continue
        hits = result.get("hits")
        if isinstance(hits, list):
            for hit in hits:
                if isinstance(hit, dict) and isinstance(hit.get("chunk_id"), str):
                    returned.add(hit["chunk_id"])
    return returned


def verify_final_answer(
    state: State,
    candidate_answer: str,
    candidate_citations: list[str],
) -> VerifierVerdict:
    """Verify the candidate final answer, parse status, and Track B citations."""
    if state.parse_error:
        reason = f"parse_error:{state.parse_error}"
        if state.tier == "small" and state.routing_mode in {"adaptive", "cascade"}:
            return VerifierVerdict(action="escalate", reasons=[reason])
        return _retry_or_escalate(state, reason)

    if not candidate_answer.strip():
        return _retry_or_escalate(state, "empty_final_answer")

    returned_chunk_ids = collect_search_policy_chunk_ids(state)
    if returned_chunk_ids and not candidate_citations:
        return _retry_or_escalate(state, "missing_citations_after_search_policy")

    for cid in candidate_citations:
        if cid not in returned_chunk_ids:
            return _retry_or_escalate(state, f"hallucinated_citation:{cid}")

    return VerifierVerdict(action="ok")
