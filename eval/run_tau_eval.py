"""Track A runner: tau2-bench retail x routing modes x trials, on local Ollama.

Usage:
    uv run python -m eval.run_tau_eval --split pilot
    uv run python -m eval.run_tau_eval --split dev --modes always_small,adaptive --num-trials 2

Each `(task_id, routing_mode, trial)` runs one tau2 `Orchestrator` simulation with
`TauPolicyAgent` and is scored deterministically (DB hash + substring communicate
scoring: no external judge, $0). One `TauTaskRunRecord` line is appended to
`<output_dir>/<split>_runs.jsonl` as soon as a run finishes, so an interrupted run resumes
without redoing completed triples. `<split>_summary.json` + a rich table are written at the
end. Never run `--split test` before the Week-5 freeze (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, get_args

from rich.console import Console
from rich.table import Table

from src import config
from src.schemas import (
    RoutingMode,
    TauModeSummary,
    TauSplit,
    TauTaskRunRecord,
    TraceRecord,
)

os.environ.setdefault("TAU2_DATA_DIR", str(config.TAU2_DATA_DIR))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from eval.splits import build_retail_splits, setup_tau2_env  # noqa: E402

log = logging.getLogger("eval.run_tau_eval")

PASS_EPS = 1e-9
DEFAULT_MODES = "always_small,always_strong,adaptive"
RETAIL_FILES = ("db.json", "policy.md", "tasks.json", "split_tasks.json")
# tau2 termination reasons that mean "the run itself broke", not "the agent lost".
ERROR_TERMINATIONS = frozenset(
    {"agent_error", "user_error", "infrastructure_error", "unexpected_error"}
)

Triple = tuple[str, str, int]  # (task_id, routing_mode, trial)


class EvalSetupError(RuntimeError):
    """Missing data / bad arguments: reported once, process exits non-zero."""


# =============================================================================== preflight


def retail_data_dir() -> Path:
    return config.TAU2_DATA_DIR / "tau2" / "domains" / config.TAU_DOMAIN


def check_tau2_data() -> None:
    """Fail loudly (with the fix command) if tau2 retail files are missing."""
    rdir = retail_data_dir()
    missing = [f for f in RETAIL_FILES if not (rdir / f).is_file()]
    if missing:
        raise EvalSetupError(
            f"tau2 retail data missing under {rdir}: {', '.join(missing)}.\n"
            "Fetch it with:  uv run python -m data.fetch_tau2"
        )


def parse_modes(raw: str) -> list[RoutingMode]:
    valid = get_args(RoutingMode)
    modes: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if part not in valid:
            raise EvalSetupError(f"unknown routing mode {part!r}; expected one of {valid}")
        if part not in modes:
            modes.append(part)
    if not modes:
        raise EvalSetupError("--modes is empty")
    return modes  # type: ignore[return-value]


# =============================================================================== metrics


def is_pass(reward: float) -> bool:
    return reward >= 1.0 - PASS_EPS


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]); 0.0 for an empty sequence."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def pass_hat(per_task_passes: Sequence[int], n: int, k: int) -> float:
    """Unbiased pass^k = mean_i C(c_i, k) / C(n, k) over tasks (c_i passes out of n trials)."""
    if not per_task_passes:
        raise ValueError("no tasks")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    denom = math.comb(n, k)
    return sum(math.comb(c, k) / denom for c in per_task_passes) / len(per_task_passes)


def summarize_mode(
    records: Sequence[TauTaskRunRecord],
    *,
    routing_mode: RoutingMode,
    split: TauSplit,
    num_trials: int,
) -> TauModeSummary:
    """Aggregate the runs of one routing mode (one record per task x trial).

    pass^1 = mean_i(c_i / n); pass^k = mean_i(C(c_i, k) / C(n, k)), n = k = num_trials.
    Rates: strong_call_ratio = strong LLM calls / LLM calls; escalation_rate = escalated
    turns / turns; guard_block_rate = guard blocks / (executed tool calls + guard blocks);
    latency percentiles are the mean of the per-run p50 / p95 over runs that had turns.
    """
    recs = [r for r in records if r.routing_mode == routing_mode and r.trial < num_trials]
    if not recs:
        raise ValueError(f"no runs for mode {routing_mode!r}")
    by_task: dict[str, list[TauTaskRunRecord]] = defaultdict(list)
    for r in recs:
        by_task[r.task_id].append(r)
    for tid, rs in by_task.items():
        if len({r.trial for r in rs}) != num_trials:
            raise ValueError(
                f"task {tid} mode {routing_mode}: {len({r.trial for r in rs})} trials, "
                f"expected {num_trials} (incomplete run)"
            )
    passes = [sum(is_pass(r.reward) for r in rs) for rs in by_task.values()]
    n = num_trials
    pass_at_1 = sum(c / n for c in passes) / len(passes)
    pass_at_k = pass_hat(passes, n, n)

    total_tokens = [r.input_tokens + r.cached_input_tokens + r.output_tokens for r in recs]
    llm_calls = sum(r.n_llm_calls for r in recs)
    turns = sum(r.n_turns for r in recs)
    attempted_tools = sum(r.n_tool_calls + r.n_guard_blocks for r in recs)
    with_turns = [r for r in recs if r.n_turns > 0]

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return TauModeSummary(
        routing_mode=routing_mode,
        split=split,
        num_tasks=len(by_task),
        num_trials=n,
        pass_at_1=pass_at_1,
        pass_at_k=pass_at_k,
        db_match_rate=_mean([1.0 if r.db_match is True else 0.0 for r in recs]),
        mean_tokens_per_task=_mean(total_tokens),
        strong_call_ratio=(sum(r.n_strong_calls for r in recs) / llm_calls) if llm_calls else 0.0,
        escalation_rate=(sum(r.n_escalations for r in recs) / turns) if turns else 0.0,
        guard_block_rate=(
            sum(r.n_guard_blocks for r in recs) / attempted_tools if attempted_tools else 0.0
        ),
        mean_wall_time_s=_mean([r.wall_time_s for r in recs]),
        p50_turn_latency_ms=percentile([r.p50_turn_latency_ms for r in with_turns], 50),
        p95_turn_latency_ms=percentile([r.p95_turn_latency_ms for r in with_turns], 95),
        error_count=sum(r.status == "error" for r in recs),
    )


# =============================================================================== checkpoint


def runs_path(output_dir: Path, split: TauSplit) -> Path:
    return output_dir / f"{split}_runs.jsonl"


def summary_path(output_dir: Path, split: TauSplit) -> Path:
    return output_dir / f"{split}_summary.json"


def load_run_records(path: Path, split: TauSplit) -> list[TauTaskRunRecord]:
    """Read the runs file; the LAST line per (task, mode, trial) wins (error retries)."""
    if not path.is_file():
        return []
    latest: dict[Triple, TauTaskRunRecord] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = TauTaskRunRecord.model_validate_json(line)
        except ValueError as exc:
            raise EvalSetupError(f"{path}:{lineno}: invalid run record: {exc}") from exc
        if rec.split != split:
            continue
        latest[(rec.task_id, rec.routing_mode, rec.trial)] = rec
    return list(latest.values())


def completed_triples(records: Sequence[TauTaskRunRecord]) -> set[Triple]:
    """Triples that finished without an infrastructure error (errors are retried)."""
    return {(r.task_id, r.routing_mode, r.trial) for r in records if r.status == "ok"}


def append_run_record(path: Path, rec: TauTaskRunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(rec.model_dump_json() + "\n")
        fh.flush()


# =============================================================================== traces


def trace_offset(trace_path: Path) -> int:
    """Byte size of the trace file before a run (0 if absent): later lines are this run's."""
    return trace_path.stat().st_size if trace_path.is_file() else 0


def collect_traces(
    trace_path: Path, offset: int, *, task_id: str, routing_mode: str, trial: int
) -> list[TraceRecord]:
    """Trace records appended after `offset` for exactly this (A, task, mode, trial)."""
    if not trace_path.is_file():
        return []
    with trace_path.open("rb") as fh:
        fh.seek(offset)
        raw = fh.read().decode("utf-8", errors="replace")
    out: list[TraceRecord] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            rec = TraceRecord.model_validate_json(line)
        except ValueError:
            log.warning("skipping unparseable trace line in %s", trace_path)
            continue
        if (
            rec.track == "A"
            and rec.task_id == task_id
            and rec.routing_mode == routing_mode
            and rec.trial == trial
        ):
            out.append(rec)
    return out


def trace_metrics(traces: Sequence[TraceRecord]) -> dict[str, Any]:
    lat = [t.latency_ms for t in traces]
    return {
        "n_turns": len(traces),
        "n_llm_calls": sum(len(t.llm_calls) for t in traces),
        "n_strong_calls": sum(c.tier == "strong" for t in traces for c in t.llm_calls),
        "n_escalations": sum(t.escalated for t in traces),
        "n_tool_calls": sum(len(t.tool_calls) for t in traces),
        "n_guard_blocks": sum(len(t.guard_blocks) for t in traces),
        "input_tokens": sum(t.input_tokens for t in traces),
        "cached_input_tokens": sum(t.cached_input_tokens for t in traces),
        "output_tokens": sum(t.output_tokens for t in traces),
        "p50_turn_latency_ms": percentile(lat, 50),
        "p95_turn_latency_ms": percentile(lat, 95),
    }


# =============================================================================== simulation


class RunContext:
    """Immutable per-invocation settings shared by every run."""

    def __init__(
        self,
        *,
        split: TauSplit,
        small_model: str | None,
        strong_model: str | None,
        small_think: bool | None = None,
        strong_think: bool | None = None,
        user_llm: str,
        trace_path: Path,
    ) -> None:
        self.split = split
        self.small_model = small_model
        self.strong_model = strong_model
        self.small_think = small_think
        self.strong_think = strong_think
        self.user_llm = user_llm
        self.trace_path = trace_path


def run_seed(task_id: str, trial: int) -> int:
    """Deterministic 31-bit seed paired across modes for a given (task_id, trial)."""
    digest = hashlib.sha256(f"{config.TAU_SPLIT_SEED}:{task_id}:{trial}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def user_llm_args(user_llm: str) -> dict[str, Any]:
    if user_llm.startswith("ollama"):
        return {
            "temperature": 0.0,
            "api_base": config.OLLAMA_BASE_URL,
            "think": False,  # disable qwen3 thinking through LiteLLM
            "num_ctx": config.OLLAMA_NUM_CTX,
        }
    return {"temperature": 0.0}


def user_simulator_guidelines(*, use_tools: bool = False) -> str:
    """Append a strict stop-token reminder to tau2's text guidelines to avoid goodbye loops."""
    from tau2.data_model.persona import PersonaConfig
    from tau2.user.guidelines import simulation_guidelines

    base = simulation_guidelines(PersonaConfig(), mode="text", use_tools=use_tools)
    addendum = (
        "\n- Never repeat thank-you or goodbye messages. The moment all goals in your scenario "
        "are resolved—or when you thank the agent and wrap up—you MUST include '###STOP###' in "
        "that same message to end the conversation."
    )
    return f"{base}{addendum}"


def normalize_task_for_deterministic_eval(task: Any) -> Any:
    """Deep-copy `task` and map `NL_ASSERTION -> COMMUNICATE` in `reward_basis`.

    Upstream `tau2-bench@65e418bb` sets `reward_basis = ["DB", "NL_ASSERTION"]` on retail tasks,
    causing `EvaluationType.ALL` to call an external OpenAI judge (`DEFAULT_LLM_NL_ASSERTIONS`).
    Mapping `NL_ASSERTION` to `COMMUNICATE` restores deterministic `[DB, COMMUNICATE]` scoring
    with `CommunicateScorer.SUBSTRING` at $0 cost.
    """
    copied = task.model_copy(deep=True) if hasattr(task, "model_copy") else copy.deepcopy(task)
    criteria = getattr(copied, "evaluation_criteria", None)
    basis = getattr(criteria, "reward_basis", None) if criteria is not None else None
    if basis is not None:
        normalized: list[Any] = []
        for item in basis:
            val = item.value if isinstance(item, Enum) else item
            if val == "NL_ASSERTION":
                mapped = type(item)("COMMUNICATE") if isinstance(item, Enum) else "COMMUNICATE"
            else:
                mapped = item
            if mapped not in normalized:
                normalized.append(mapped)
        criteria.reward_basis = normalized
    return copied


def _user_tools(env: Any, task: Any) -> list[Any] | None:
    """Optional caller tools for `UserSimulator`; `None` when the domain has none (retail)."""
    get_ut = getattr(env, "get_user_tools", None)
    if get_ut is None:
        return None
    user_tools = getattr(task, "user_tools", None)
    try:
        tools = get_ut(include=user_tools) if user_tools is not None else get_ut()
    except TypeError:
        try:
            tools = get_ut()
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001 - retail raises ValueError("User tools not available")
        return None
    return tools or None


def load_split_tasks(split: TauSplit) -> list[Any]:
    """tau2 `Task` objects of the locked split, in split order."""
    setup_tau2_env()
    from tau2.domains.retail.environment import get_tasks

    tasks = get_tasks(config.TAU_TASK_SPLIT)
    by_id = {str(t.id): t for t in tasks}
    ids = build_retail_splits(list(by_id))[split]
    return [by_id[i] for i in ids]


def execute_simulation(task: Any, mode: RoutingMode, trial: int, ctx: RunContext) -> Any:
    """Blocking: one tau2 simulation + evaluation. Returns tau2's `SimulationRun`."""
    setup_tau2_env()
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.domains.retail.environment import get_environment
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    from src.tau_agent import TauPolicyAgent  # written by agent-author (SPEC §16)

    eval_task = normalize_task_for_deterministic_eval(task)
    task_id = str(eval_task.id)
    seed = run_seed(task_id, trial)
    env = get_environment()
    agent = TauPolicyAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        routing_mode=mode,
        small_model=ctx.small_model,
        strong_model=ctx.strong_model,
        small_think=ctx.small_think,
        strong_think=ctx.strong_think,
        trace_path=ctx.trace_path,
        task_id=task_id,
        trial=trial,
        seed=seed,
    )
    user_tools = _user_tools(env, eval_task)
    user = UserSimulator(
        llm=ctx.user_llm,
        instructions=str(eval_task.user_scenario),
        tools=user_tools,
        llm_args=user_llm_args(ctx.user_llm),
        global_guidelines_override=user_simulator_guidelines(use_tools=bool(user_tools)),
    )
    orchestrator = Orchestrator(
        domain=config.TAU_DOMAIN,
        agent=agent,
        user=user,
        environment=env,
        task=eval_task,
        max_steps=config.TAU_ORCHESTRATOR_MAX_STEPS,
        max_errors=config.TAU_ORCHESTRATOR_MAX_ERRORS,
        seed=seed,
    )
    return run_simulation(
        orchestrator,
        evaluation_type=EvaluationType.ALL,
        # SUBSTRING: deterministic and offline (the default SEMANTIC scorer calls an OpenAI judge).
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )


def _termination_str(sim: Any) -> str:
    reason = getattr(sim, "termination_reason", None)
    return str(getattr(reason, "value", reason))


async def run_one(task: Any, mode: RoutingMode, trial: int, ctx: RunContext) -> TauTaskRunRecord:
    """Run one triple in a worker thread and fold tau2 result + traces into a record."""
    task_id = str(task.id)
    offset = trace_offset(ctx.trace_path)
    start = time.perf_counter()
    error: str | None = None
    reward = 0.0
    db_match: bool | None = None
    termination = "unexpected_error"
    try:
        sim = await asyncio.to_thread(execute_simulation, task, mode, trial, ctx)
    except Exception as exc:  # noqa: BLE001 - recorded loudly in the run record + exit code
        error = f"{type(exc).__name__}: {exc}"
        log.exception("run failed: task=%s mode=%s trial=%d", task_id, mode, trial)
    else:
        reward_info = getattr(sim, "reward_info", None)
        if reward_info is None:
            error = "tau2 returned no reward_info"
            termination = _termination_str(sim)
        else:
            reward = float(reward_info.reward)
            db_check = getattr(reward_info, "db_check", None)
            db_match = db_check.db_match if db_check else None
            termination = _termination_str(sim)
            if termination in ERROR_TERMINATIONS:
                error = f"tau2 termination_reason={termination}"
    wall = time.perf_counter() - start
    traces = collect_traces(ctx.trace_path, offset, task_id=task_id, routing_mode=mode, trial=trial)
    return TauTaskRunRecord(
        task_id=task_id,
        split=ctx.split,
        routing_mode=mode,
        trial=trial,
        reward=reward,
        db_match=db_match,
        termination_reason=termination,
        wall_time_s=wall,
        status="error" if error else "ok",
        error=error,
        timestamp=datetime.now(UTC).isoformat(),
        **trace_metrics(traces),
    )


# =============================================================================== orchestration


def render_summary(summaries: Sequence[TauModeSummary], console: Console) -> None:
    table = Table(title="tau2 retail -- routing mode comparison")
    for col in (
        "mode", "tasks", "trials", "pass^1", "pass^k", "db_match", "tok/task",
        "strong%", "escal%", "guard%", "wall s", "p50 ms", "p95 ms", "errors",
    ):  # fmt: skip
        table.add_column(col, justify="left" if col == "mode" else "right")
    for s in summaries:
        table.add_row(
            s.routing_mode,
            str(s.num_tasks),
            str(s.num_trials),
            f"{s.pass_at_1:.3f}",
            f"{s.pass_at_k:.3f}",
            f"{s.db_match_rate:.3f}",
            f"{s.mean_tokens_per_task:.0f}",
            f"{s.strong_call_ratio * 100:.1f}",
            f"{s.escalation_rate * 100:.1f}",
            f"{s.guard_block_rate * 100:.1f}",
            f"{s.mean_wall_time_s:.1f}",
            f"{s.p50_turn_latency_ms:.0f}",
            f"{s.p95_turn_latency_ms:.0f}",
            str(s.error_count),
        )
    console.print(table)


async def run_tau_eval(
    *,
    split: TauSplit = "pilot",
    modes: Sequence[RoutingMode] = ("always_small", "always_strong", "adaptive"),
    num_trials: int = 1,
    max_concurrency: int = 1,
    small_model: str | None = None,
    strong_model: str | None = None,
    small_think: bool | None = None,
    strong_think: bool | None = None,
    user_llm: str = config.TAU_USER_LLM,
    output_dir: Path = config.TAU_EVAL_DIR,
    trace_path: Path = config.TRACES_PATH,
    resume: bool = True,
    console: Console | None = None,
) -> list[TauModeSummary]:
    """Run all missing (task, mode, trial) triples, then write + show the summary."""
    console = console or Console()
    if num_trials < 1 or max_concurrency < 1:
        raise EvalSetupError("--num-trials and --max-concurrency must be >= 1")
    output_dir = Path(output_dir)
    trace_path = Path(trace_path)
    runs_file = runs_path(output_dir, split)
    if not resume and runs_file.exists():
        runs_file.unlink()
    existing = load_run_records(runs_file, split)
    done = completed_triples(existing)

    tasks = load_split_tasks(split)
    resolved_small = small_model or config.SMALL_MODEL or config.TAU_SMALL_MODEL
    resolved_strong = strong_model or config.STRONG_MODEL or config.TAU_STRONG_MODEL
    resolved_small_think = config.TAU_SMALL_THINK if small_think is None else small_think
    resolved_strong_think = config.TAU_STRONG_THINK if strong_think is None else strong_think
    ctx = RunContext(
        split=split,
        small_model=small_model,
        strong_model=strong_model,
        small_think=small_think,
        strong_think=strong_think,
        user_llm=user_llm,
        trace_path=trace_path,
    )
    jobs = [
        (task, mode, trial)
        for task in tasks
        for trial in range(num_trials)
        for mode in modes
        if (str(task.id), mode, trial) not in done
    ]
    total = len(tasks) * num_trials * len(modes)
    console.print(
        f"split={split} tasks={len(tasks)} modes={list(modes)} trials={num_trials}: "
        f"{total - len(jobs)} done, {len(jobs)} to run"
    )

    sem = asyncio.Semaphore(max_concurrency)
    counter = 0

    async def _worker(task: Any, mode: RoutingMode, trial: int) -> None:
        nonlocal counter
        async with sem:
            rec = await run_one(task, mode, trial, ctx)
        append_run_record(runs_file, rec)
        counter += 1
        console.print(
            f"[{counter}/{len(jobs)}] task={rec.task_id} mode={mode} trial={trial} "
            f"reward={rec.reward:.2f} db_match={rec.db_match} term={rec.termination_reason} "
            f"status={rec.status} {rec.wall_time_s:.0f}s",
            markup=False,
        )

    await asyncio.gather(*(_worker(*job) for job in jobs))

    records = load_run_records(runs_file, split)
    task_ids = {str(t.id) for t in tasks}
    records = [r for r in records if r.task_id in task_ids]
    summaries = [
        summarize_mode(records, routing_mode=m, split=split, num_trials=num_trials) for m in modes
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path(output_dir, split).write_text(
        json.dumps(
            {
                "split": split,
                "num_trials": num_trials,
                "task_ids": [str(t.id) for t in tasks],
                "config": {
                    "small_model": resolved_small,
                    "strong_model": resolved_strong,
                    "small_think": resolved_small_think,
                    "strong_think": resolved_strong_think,
                    "user_llm": user_llm,
                },
                "modes": {s.routing_mode: s.model_dump() for s in summaries},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    render_summary(summaries, console)
    return summaries


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.run_tau_eval", description="Track A: tau2-bench retail evaluation"
    )
    p.add_argument("--split", choices=get_args(TauSplit), default="pilot")
    p.add_argument("--modes", default=DEFAULT_MODES, help="comma-separated routing modes")
    p.add_argument("--num-trials", type=int, default=1)
    p.add_argument("--max-concurrency", type=int, default=1)
    p.add_argument("--small-model", default=None)
    p.add_argument("--strong-model", default=None)
    p.add_argument(
        "--small-think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable/disable Ollama thinking for the small model",
    )
    p.add_argument(
        "--strong-think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable/disable Ollama thinking for the strong model",
    )
    p.add_argument("--user-llm", default=config.TAU_USER_LLM)
    p.add_argument("--output-dir", type=Path, default=config.TAU_EVAL_DIR)
    p.add_argument("--trace-path", type=Path, default=config.TRACES_PATH)
    p.add_argument("--no-resume", action="store_true", help="discard previous runs of this split")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=config.LOG_LEVEL, stream=sys.stderr)
    err = Console(stderr=True)
    try:
        check_tau2_data()
        modes = parse_modes(args.modes)
        summaries = asyncio.run(
            run_tau_eval(
                split=args.split,
                modes=modes,
                num_trials=args.num_trials,
                max_concurrency=args.max_concurrency,
                small_model=args.small_model,
                strong_model=args.strong_model,
                small_think=args.small_think,
                strong_think=args.strong_think,
                user_llm=args.user_llm,
                output_dir=args.output_dir,
                trace_path=args.trace_path,
                resume=not args.no_resume,
            )
        )
    except EvalSetupError as exc:
        err.print(f"ERROR: {exc}", markup=False)
        return 2
    errors = sum(s.error_count for s in summaries)
    if errors:
        err.print(
            f"ERROR: {errors} run(s) failed -- see error fields in the runs file", markup=False
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
