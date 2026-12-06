"""Rich CLI and multi-turn REPL for Track B (`SPEC.md §13`).

Rules (see CLAUDE.md):
- Strictly no `print()` in `src/` (ruff `T20`); all terminal output goes through Rich `Console`.
- Multi-turn REPL passes `messages` explicitly between turns (no LangGraph checkpointer).
- `src.core.policy_engine` is imported lazily inside `build_track_b_runtime()` so the CLI
  can be tested standalone with stubbed runtimes.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, Protocol, get_args

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src import config
from src.mcp_client import MCPClientManager
from src.schemas import FinalAnswer, RoutingMode, State, Track
from src.telemetry import append_trace, build_trace_record

logger = logging.getLogger(__name__)

EXIT_COMMANDS: frozenset[str] = frozenset({"exit", "quit"})


class TurnRunner(Protocol):
    """Protocol implemented by `PolicyEngine` (and test stubs) for executing one turn."""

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
    ) -> State: ...


RuntimeFactory = Callable[..., AbstractAsyncContextManager[TurnRunner]]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (`SPEC.md §13`)."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Track B Customer-Ops Agent CLI (Olist SQL + Brazilian Consumer Law MCP).",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Run a single query and exit (omit to enter interactive multi-turn REPL).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(get_args(RoutingMode)),
        default=None,
        help="Routing mode (defaults to config.ROUTING_MODE).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override local Ollama dev model (config.OLLAMA_DEV_MODEL).",
    )
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=None,
        help="JSONL output path for turn traces (defaults to config.TRACES_PATH).",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Render a Rich summary table of the turn TraceRecord.",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default="cli",
        help="Task identifier recorded in State and TraceRecord (default: 'cli').",
    )
    return parser


@asynccontextmanager
async def build_track_b_runtime(
    *,
    model: str | None = None,
    trace_path: Path | None = None,
) -> AsyncIterator[TurnRunner]:
    """Lazily import `src.core.policy_engine` and wire MCP servers + Ollama client."""
    from src.core.policy_engine import TRACK_B_SYSTEM_PROMPT, OllamaLLMClient, PolicyEngine

    resolved_trace_path = config.TRACES_PATH if trace_path is None else Path(trace_path)
    small_override = model
    strong_override = (
        model
        if (
            model is not None
            and config.STRONG_MODEL is None
            and os.environ.get("OLLAMA_STRONG_MODEL") is None
        )
        else None
    )

    async with MCPClientManager() as mcp_client:
        tools = await mcp_client.list_tools()
        llm = OllamaLLMClient()
        try:
            engine = PolicyEngine(
                llm,
                mcp_client,
                tools=tools,
                small_model=small_override,
                strong_model=strong_override,
                system_prompt=TRACK_B_SYSTEM_PROMPT,
                trace_path=resolved_trace_path,
                trace_builder=build_trace_record,
                trace_writer=append_trace,
            )
            yield engine
        finally:
            aclose = getattr(llm, "aclose", None)
            if callable(aclose):
                await aclose()


def render_turn_result(
    state: State,
    *,
    console: Console,
    show_trace: bool = False,
) -> None:
    """Render the turn's `FinalAnswer` panel and optional `TraceRecord` summary table."""
    final: FinalAnswer = state.final or FinalAnswer(
        status="failed",
        answer="",
        error="no_final_answer",
    )

    if final.status == "ok":
        body_parts = [final.answer or "(empty answer)"]
        if final.citations:
            body_parts.append(f"\n[bold cyan]Citations:[/bold cyan] {', '.join(final.citations)}")
        console.print(
            Panel(
                "\n".join(body_parts),
                title="[bold green]Assistant[/bold green]",
                border_style="green",
            )
        )
    else:
        err_msg = final.error or "unknown error"
        body = f"[bold red]Status:[/bold red] failed\n[bold red]Error:[/bold red] {err_msg}"
        if final.answer:
            body += f"\n\n{final.answer}"
        console.print(
            Panel(
                body,
                title="[bold red]Turn Failed[/bold red]",
                border_style="red",
            )
        )

    if show_trace:
        trace = state.trace if state.trace is not None else build_trace_record(state)
        table = Table(title="Turn Trace", show_header=True, header_style="bold magenta")
        table.add_column("Field", style="cyan", no_wrap=True)
        table.add_column("Value")

        cost_display = f"${trace.cost_usd:.6f}" if trace.cost_usd is not None else "N/A"
        guard_summary = (
            ", ".join(f"{g.tool_name}:{g.rule}" for g in trace.guard_blocks)
            if trace.guard_blocks
            else "none"
        )
        verifier_summary = (
            ", ".join(v.action for v in trace.verifier_actions)
            if trace.verifier_actions
            else "none"
        )

        table.add_row("trace_id", trace.trace_id)
        table.add_row("task_id / turn", f"{trace.task_id} / {trace.turn_index}")
        table.add_row("routing_mode", trace.routing_mode)
        table.add_row("initial_tier", trace.initial_tier)
        table.add_row("escalated", str(trace.escalated))
        table.add_row("steps / retries", f"{trace.steps} / {trace.retries}")
        table.add_row("tool_calls", ", ".join(trace.tool_calls) if trace.tool_calls else "none")
        table.add_row("guard_blocks", guard_summary)
        table.add_row("verifier_actions", verifier_summary)
        table.add_row(
            "tokens (in/cached/out)",
            f"{trace.input_tokens} / {trace.cached_input_tokens} / {trace.output_tokens}",
        )
        table.add_row("cost_usd", cost_display)
        table.add_row("latency_ms", f"{trace.latency_ms:.1f}")
        table.add_row("status", trace.status)
        if trace.error:
            table.add_row("error", trace.error)

        console.print(table)


def _merge_next_messages(
    prior_with_user: list[dict[str, Any]],
    state: State,
) -> list[dict[str, Any]]:
    """Build explicit message list for the following REPL turn (no checkpointer)."""
    next_messages = (
        [dict(m) for m in state.messages] if state.messages else [dict(m) for m in prior_with_user]
    )
    if state.final is not None and state.final.answer:
        already_recorded = (
            bool(next_messages)
            and next_messages[-1].get("role") == "assistant"
            and next_messages[-1].get("content") == state.final.answer
        )
        if not already_recorded:
            next_messages.append({"role": "assistant", "content": state.final.answer})
    return next_messages


async def run_single_turn(
    engine: TurnRunner,
    query: str,
    *,
    messages: list[dict[str, Any]] | None = None,
    mode: RoutingMode | None = None,
    task_id: str = "cli",
    turn_index: int = 0,
    console: Console | None = None,
    show_trace: bool = False,
) -> tuple[State, list[dict[str, Any]]]:
    """Execute one turn, render its output with Rich, and return `(state, next_messages)`."""
    active_console = console if console is not None else Console()
    effective_mode: RoutingMode = config.ROUTING_MODE if mode is None else mode

    turn_messages = [dict(m) for m in messages] if messages is not None else []
    turn_messages.append({"role": "user", "content": query})

    state = await engine.run_turn(
        turn_messages,
        track="B",
        task_id=task_id,
        turn_index=turn_index,
        routing_mode=effective_mode,
        max_steps=config.MAX_STEPS_TRACK_B,
        max_llm_calls=config.MAX_LLM_CALLS_TRACK_B,
    )
    render_turn_result(state, console=active_console, show_trace=show_trace)
    next_messages = _merge_next_messages(turn_messages, state)
    return state, next_messages


async def run_repl(
    engine: TurnRunner,
    *,
    mode: RoutingMode | None = None,
    task_id: str = "cli",
    console: Console | None = None,
    show_trace: bool = False,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    """Interactive multi-turn REPL passing `messages` explicitly across turns."""
    active_console = console if console is not None else Console()
    effective_mode: RoutingMode = config.ROUTING_MODE if mode is None else mode
    read_input = input_fn if input_fn is not None else active_console.input

    active_console.print(
        Panel(
            f"Track B Ops Agent REPL (mode=[bold]{effective_mode}[/bold], "
            f"task_id=[bold]{task_id}[/bold]). "
            "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
            title="[bold blue]mcp-ops-agent[/bold blue]",
            border_style="blue",
        )
    )

    messages: list[dict[str, Any]] = []
    turn_index = 0
    last_status: str = "ok"

    while True:
        try:
            raw_query = read_input("[bold yellow]You > [/bold yellow]")
        except (EOFError, KeyboardInterrupt):
            active_console.print("[dim]Exiting REPL.[/dim]")
            break

        query = raw_query.strip()
        if not query:
            continue
        if query.lower() in EXIT_COMMANDS:
            active_console.print("[dim]Goodbye.[/dim]")
            break

        state, messages = await run_single_turn(
            engine,
            query,
            messages=messages,
            mode=effective_mode,
            task_id=task_id,
            turn_index=turn_index,
            console=active_console,
            show_trace=show_trace,
        )
        turn_index += 1
        last_status = state.final.status if state.final is not None else "failed"

    return 0 if last_status == "ok" else 1


async def async_main(
    argv: list[str] | None = None,
    *,
    console: Console | None = None,
    runtime_factory: RuntimeFactory | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    """Async entrypoint supporting both `-q` single-turn and interactive REPL modes."""
    parser = build_parser()
    args = parser.parse_args(argv)

    active_console = console if console is not None else Console()
    effective_mode: RoutingMode = config.ROUTING_MODE if args.mode is None else args.mode
    effective_trace_path: Path = (
        config.TRACES_PATH if args.trace_path is None else Path(args.trace_path)
    )
    factory = runtime_factory if runtime_factory is not None else build_track_b_runtime

    try:
        async with factory(model=args.model, trace_path=effective_trace_path) as engine:
            if args.query is not None:
                state, _ = await run_single_turn(
                    engine,
                    args.query,
                    mode=effective_mode,
                    task_id=args.task_id,
                    turn_index=0,
                    console=active_console,
                    show_trace=args.show_trace,
                )
                status = state.final.status if state.final is not None else "failed"
                return 0 if status == "ok" else 1

            return await run_repl(
                engine,
                mode=effective_mode,
                task_id=args.task_id,
                console=active_console,
                show_trace=args.show_trace,
                input_fn=input_fn,
            )
    except Exception as exc:
        logger.exception("Track B CLI runtime failed")
        active_console.print(
            Panel(
                f"[bold red]Runtime error:[/bold red] {type(exc).__name__}: {exc}",
                title="[bold red]CLI Error[/bold red]",
                border_style="red",
            )
        )
        return 1


def main(
    argv: list[str] | None = None,
    *,
    console: Console | None = None,
    runtime_factory: RuntimeFactory | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    """Synchronous CLI entrypoint returning process exit code (`0` ok, `1` failed)."""
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return asyncio.run(
        async_main(
            argv,
            console=console,
            runtime_factory=runtime_factory,
            input_fn=input_fn,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
