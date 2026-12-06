"""Offline tests for eval/splits.py and eval/run_tau_eval.py (no tau2 runtime, no Ollama)."""

from __future__ import annotations

import asyncio
import io
import json
import math
import sys
from enum import StrEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import BaseModel
from rich.console import Console

from data import fetch_tau2
from eval import run_tau_eval as rte
from eval import splits
from src import config
from src.schemas import TauTaskRunRecord, TraceRecord

# --------------------------------------------------------------------------- helpers

IDS = [str(i) for i in range(114)]


def make_run(
    task_id: str = "1",
    mode: str = "adaptive",
    trial: int = 0,
    reward: float = 1.0,
    **kw,
) -> TauTaskRunRecord:
    base = {
        "task_id": task_id,
        "split": "pilot",
        "routing_mode": mode,
        "trial": trial,
        "reward": reward,
        "db_match": reward >= 1.0,
        "termination_reason": "user_stop",
        "status": "ok",
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    base.update(kw)
    return TauTaskRunRecord(**base)


def make_trace(
    task_id: str,
    mode: str,
    trial: int,
    *,
    track: str = "A",
    tiers: tuple[str, ...] = ("small",),
    escalated: bool = False,
    tools: tuple[str, ...] = (),
    latency: float = 100.0,
) -> TraceRecord:
    return TraceRecord(
        trace_id=f"t-{task_id}-{mode}-{trial}-{latency}",
        timestamp="2026-01-01T00:00:00+00:00",
        track=track,
        task_id=task_id,
        trial=trial,
        routing_mode=mode,
        route_features={},
        initial_tier="small",
        escalated=escalated,
        llm_calls=[
            {"model": "m", "tier": t, "usage": {"input_tokens": 10, "output_tokens": 5}}
            for t in tiers
        ],
        tool_calls=list(tools),
        guard_blocks=[],
        input_tokens=10 * len(tiers),
        cached_input_tokens=1,
        output_tokens=5 * len(tiers),
        latency_ms=latency,
        status="ok",
    )


def write_traces(path: Path, traces: list[TraceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for t in traces:
            fh.write(t.model_dump_json() + "\n")


# --------------------------------------------------------------------------- splits


def test_split_sizes_and_invariants():
    s = splits.build_retail_splits(IDS)
    assert len(s["dev"]) == 15
    assert len(s["test"]) == 35
    assert len(s["pilot"]) == 5
    assert not set(s["dev"]) & set(s["test"])
    assert set(s["pilot"]) <= set(s["dev"])
    assert s["pilot"] == s["dev"][:5]
    assert len(set(s["dev"]) | set(s["test"])) == 50
    assert set(s["dev"]) | set(s["test"]) <= set(IDS)


def test_split_is_deterministic_and_order_independent():
    a = splits.build_retail_splits(IDS)
    b = splits.build_retail_splits(list(reversed(IDS)))
    assert a == b
    assert a != splits.build_retail_splits(IDS, seed=config.TAU_SPLIT_SEED + 1)


def test_split_sorts_numerically_when_all_digits():
    # lexicographic order would put "10" before "2"; numeric must make both inputs equal.
    ids = [str(i) for i in range(60)]
    assert splits.build_retail_splits(ids) == splits.build_retail_splits(sorted(ids))
    assert splits._sorted_ids(["10", "2", "1"]) == ["1", "2", "10"]
    assert splits._sorted_ids(["b", "a10", "a2"]) == ["a10", "a2", "b"]


def test_split_rejects_bad_input():
    with pytest.raises(ValueError, match="at least 50"):
        splits.build_retail_splits(IDS[:49])
    with pytest.raises(ValueError, match="duplicates"):
        splits.build_retail_splits(IDS + ["3"])
    with pytest.raises(ValueError, match="total_tasks"):
        splits.build_retail_splits(IDS, dev_size=10)
    with pytest.raises(ValueError, match="pilot_size"):
        splits.build_retail_splits(IDS, pilot_size=16)


def test_get_split_task_ids(monkeypatch):
    monkeypatch.setattr(splits, "load_all_task_ids", lambda name: IDS)
    full = splits.build_retail_splits(IDS)
    for name in ("pilot", "dev", "test"):
        assert splits.get_split_task_ids(name) == full[name]
    with pytest.raises(ValueError, match="unknown split"):
        splits.get_split_task_ids("nope")  # type: ignore[arg-type]


@pytest.mark.needs_tau2
def test_real_retail_split_locked():
    ids = splits.load_all_task_ids()
    s = splits.build_retail_splits(ids)
    assert (len(s["dev"]), len(s["test"]), len(s["pilot"])) == (15, 35, 5)


# --------------------------------------------------------------------------- metrics


def test_percentile():
    assert rte.percentile([], 50) == 0.0
    assert rte.percentile([7], 95) == 7.0
    assert rte.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert rte.percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)
    assert rte.percentile([5, 1, 3], 0) == 1.0


def test_pass_hat_formula():
    # n=4 trials; tasks with 4, 2, 0 passes. pass^1 = mean(c/4); pass^2 = mean(C(c,2)/C(4,2)).
    c = [4, 2, 0]
    assert rte.pass_hat(c, 4, 1) == pytest.approx((1 + 0.5 + 0) / 3)
    assert rte.pass_hat(c, 4, 2) == pytest.approx((1 + 1 / 6 + 0) / 3)
    assert rte.pass_hat(c, 4, 4) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        rte.pass_hat(c, 4, 5)
    with pytest.raises(ValueError):
        rte.pass_hat([], 4, 1)


def test_summarize_mode_single_trial():
    recs = [
        make_run(
            "1",
            reward=1.0,
            n_turns=2,
            n_llm_calls=4,
            n_strong_calls=1,
            n_escalations=1,
            n_tool_calls=3,
            n_guard_blocks=1,
            input_tokens=100,
            cached_input_tokens=10,
            output_tokens=50,
            wall_time_s=10.0,
            p50_turn_latency_ms=100.0,
            p95_turn_latency_ms=200.0,
        ),
        make_run(
            "2",
            reward=0.0,
            db_match=False,
            n_turns=2,
            n_llm_calls=4,
            n_strong_calls=3,
            n_escalations=0,
            n_tool_calls=1,
            n_guard_blocks=0,
            input_tokens=200,
            output_tokens=40,
            wall_time_s=20.0,
            p50_turn_latency_ms=300.0,
            p95_turn_latency_ms=400.0,
        ),
        make_run("3", reward=1.0, status="error", error="boom", db_match=None),
        make_run("4", mode="always_small", reward=1.0),  # other mode: ignored
    ]
    s = rte.summarize_mode(recs, routing_mode="adaptive", split="pilot", num_trials=1)
    assert s.num_tasks == 3 and s.num_trials == 1
    assert s.pass_at_1 == pytest.approx(2 / 3)
    assert s.pass_at_k == pytest.approx(2 / 3)  # k == n == 1
    assert s.db_match_rate == pytest.approx(1 / 3)  # 1 True out of 3 runs (None counts as False)
    assert s.mean_tokens_per_task == pytest.approx((160 + 240 + 0) / 3)
    assert s.strong_call_ratio == pytest.approx(4 / 8)
    assert s.escalation_rate == pytest.approx(1 / 4)
    assert s.guard_block_rate == pytest.approx(1 / (4 + 1))
    assert s.mean_wall_time_s == pytest.approx(10.0)
    assert s.p50_turn_latency_ms == pytest.approx(200.0)  # percentile([100, 300], 50)
    assert s.p95_turn_latency_ms == pytest.approx(390.0)  # percentile([200, 400], 95)
    assert s.error_count == 1


def test_summarize_mode_multi_trial_pass_hat():
    recs = []
    for tid, rewards in {"a": [1, 1], "b": [1, 0], "c": [0, 0]}.items():
        for trial, r in enumerate(rewards):
            recs.append(make_run(tid, trial=trial, reward=float(r)))
    s = rte.summarize_mode(recs, routing_mode="adaptive", split="pilot", num_trials=2)
    assert s.pass_at_1 == pytest.approx((1 + 0.5 + 0) / 3)
    assert s.pass_at_k == pytest.approx((1 + 0 + 0) / 3)


def test_summarize_mode_errors():
    with pytest.raises(ValueError, match="no runs"):
        rte.summarize_mode([], routing_mode="adaptive", split="pilot", num_trials=1)
    with pytest.raises(ValueError, match="incomplete"):
        rte.summarize_mode(
            [make_run("1", trial=0)], routing_mode="adaptive", split="pilot", num_trials=2
        )


def test_is_pass_tolerance():
    assert rte.is_pass(1.0) and rte.is_pass(1.0 - 1e-12)
    assert not rte.is_pass(0.5) and not rte.is_pass(0.0)


# --------------------------------------------------------------------------- checkpoint


def test_checkpoint_roundtrip_and_resume_skip(tmp_path):
    path = rte.runs_path(tmp_path, "pilot")
    assert rte.load_run_records(path, "pilot") == []
    rte.append_run_record(path, make_run("1", "adaptive", 0))
    rte.append_run_record(path, make_run("2", "always_small", 1, status="error", error="x"))
    recs = rte.load_run_records(path, "pilot")
    done = rte.completed_triples(recs)
    assert done == {("1", "adaptive", 0)}  # error runs are retried, not skipped
    # a retry appended later wins over the earlier error line
    rte.append_run_record(path, make_run("2", "always_small", 1))
    recs = rte.load_run_records(path, "pilot")
    assert len(recs) == 2
    assert rte.completed_triples(recs) == {("1", "adaptive", 0), ("2", "always_small", 1)}
    # other splits are ignored
    assert rte.load_run_records(path, "dev") == []


def test_load_run_records_rejects_corrupt_line(tmp_path):
    path = tmp_path / "pilot_runs.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(rte.EvalSetupError, match="invalid run record"):
        rte.load_run_records(path, "pilot")


# --------------------------------------------------------------------------- traces


def test_collect_traces_filters_and_offsets(tmp_path):
    tp = tmp_path / "logs" / "traces.jsonl"
    assert rte.trace_offset(tp) == 0
    assert rte.collect_traces(tp, 0, task_id="1", routing_mode="adaptive", trial=0) == []
    # earlier run of the SAME triple must not be double counted
    write_traces(tp, [make_trace("1", "adaptive", 0, latency=1.0)])
    off = rte.trace_offset(tp)
    assert off > 0
    write_traces(
        tp,
        [
            make_trace("1", "adaptive", 0, latency=10.0),
            make_trace("1", "adaptive", 0, latency=20.0, escalated=True, tiers=("small", "strong")),
            make_trace("1", "adaptive", 1, latency=30.0),  # other trial
            make_trace("1", "always_small", 0, latency=40.0),  # other mode
            make_trace("2", "adaptive", 0, latency=50.0),  # other task
            make_trace("1", "adaptive", 0, track="B", latency=60.0),  # other track
        ],
    )
    got = rte.collect_traces(tp, off, task_id="1", routing_mode="adaptive", trial=0)
    assert [t.latency_ms for t in got] == [10.0, 20.0]
    m = rte.trace_metrics(got)
    assert m["n_turns"] == 2
    assert m["n_llm_calls"] == 3
    assert m["n_strong_calls"] == 1
    assert m["n_escalations"] == 1
    assert m["input_tokens"] == 30
    assert m["output_tokens"] == 15
    assert m["cached_input_tokens"] == 2
    assert m["p50_turn_latency_ms"] == pytest.approx(15.0)
    assert m["p95_turn_latency_ms"] == pytest.approx(19.5)


def test_trace_metrics_empty():
    m = rte.trace_metrics([])
    assert m["n_turns"] == 0 and m["p50_turn_latency_ms"] == 0.0


# --------------------------------------------------------------------------- preflight / CLI


def test_parse_modes():
    assert rte.parse_modes("always_small, adaptive,adaptive") == ["always_small", "adaptive"]
    with pytest.raises(rte.EvalSetupError, match="unknown routing mode"):
        rte.parse_modes("always_small,bogus")
    with pytest.raises(rte.EvalSetupError, match="empty"):
        rte.parse_modes(" , ")


def test_user_llm_args_ollama_only():
    a = rte.user_llm_args("ollama_chat/qwen3:14b")
    assert a == {
        "temperature": 0.0,
        "api_base": config.OLLAMA_BASE_URL,
        "think": False,
        "num_ctx": config.OLLAMA_NUM_CTX,
    }
    assert rte.user_llm_args("gpt-4.1") == {"temperature": 0.0}


def test_run_seed_deterministic():
    s0 = rte.run_seed("70", 0)
    assert s0 == rte.run_seed("70", 0)
    assert 0 <= s0 <= 0x7FFFFFFF
    assert s0 != rte.run_seed("70", 1)
    assert s0 != rte.run_seed("80", 0)


def test_normalize_task_for_deterministic_eval():
    class FakeRewardType(StrEnum):
        DB = "DB"
        COMMUNICATE = "COMMUNICATE"
        NL_ASSERTION = "NL_ASSERTION"
        ACTION = "ACTION"

    class FakeCriteria(BaseModel):
        reward_basis: list[FakeRewardType]

    class FakeTask(BaseModel):
        id: str
        evaluation_criteria: FakeCriteria | None = None

    orig = FakeTask(
        id="70",
        evaluation_criteria=FakeCriteria(
            reward_basis=[FakeRewardType.DB, FakeRewardType.NL_ASSERTION]
        ),
    )
    norm = rte.normalize_task_for_deterministic_eval(orig)
    assert orig.evaluation_criteria.reward_basis == [
        FakeRewardType.DB,
        FakeRewardType.NL_ASSERTION,
    ]
    assert norm is not orig
    assert norm.evaluation_criteria.reward_basis == [
        FakeRewardType.DB,
        FakeRewardType.COMMUNICATE,
    ]
    assert all(isinstance(x, FakeRewardType) for x in norm.evaluation_criteria.reward_basis)

    # Deduplicates when COMMUNICATE is already present, preserving order.
    both = FakeTask(
        id="71",
        evaluation_criteria=FakeCriteria(
            reward_basis=[
                FakeRewardType.DB,
                FakeRewardType.COMMUNICATE,
                FakeRewardType.NL_ASSERTION,
            ]
        ),
    )
    assert rte.normalize_task_for_deterministic_eval(both).evaluation_criteria.reward_basis == [
        FakeRewardType.DB,
        FakeRewardType.COMMUNICATE,
    ]

    # Leaves tasks without evaluation_criteria intact.
    empty = FakeTask(id="72", evaluation_criteria=None)
    assert rte.normalize_task_for_deterministic_eval(empty).evaluation_criteria is None


@pytest.mark.needs_tau2
def test_normalize_real_pilot_task_70():
    from tau2.data_model.tasks import RewardType
    from tau2.domains.retail.environment import get_tasks

    t70 = next(t for t in get_tasks("base") if str(t.id) == "70")
    assert RewardType.NL_ASSERTION in t70.evaluation_criteria.reward_basis
    norm = rte.normalize_task_for_deterministic_eval(t70)
    assert RewardType.NL_ASSERTION in t70.evaluation_criteria.reward_basis
    assert norm.evaluation_criteria.reward_basis == [RewardType.DB, RewardType.COMMUNICATE]


def test_execute_simulation_wires_deterministic_substring_scoring(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class FakeScorer(StrEnum):
        SUBSTRING = "substring"
        SEMANTIC = "semantic"

    class FakeScoring:
        def __init__(self, scorer=FakeScorer.SEMANTIC):
            self.scorer = scorer

    class FakeEvalType(StrEnum):
        ALL = "all"

    class FakeEnv:
        def get_tools(self):
            return ["tool_a"]

        def get_policy(self):
            return "retail policy"

        def get_user_tools(self, include=None):
            raise ValueError("User tools not available")

    class FakeAgent:
        def __init__(self, **kw):
            captured["agent_kw"] = kw

    class FakeUser:
        def __init__(self, **kw):
            captured["user_kw"] = kw

    class FakeOrchestrator:
        def __init__(self, **kw):
            captured["orch_kw"] = kw

    def fake_run_sim(orch, *, evaluation_type, communicate_scoring):
        captured["orch"] = orch
        captured["evaluation_type"] = evaluation_type
        captured["scorer"] = communicate_scoring.scorer
        return FakeSim(1.0, True)

    def _mod(name: str, **attrs) -> ModuleType:
        m = ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    fake_modules = {
        "tau2": _mod("tau2"),
        "tau2.data_model": _mod("tau2.data_model"),
        "tau2.data_model.persona": _mod("tau2.data_model.persona", PersonaConfig=lambda: None),
        "tau2.data_model.semantic_communication": _mod(
            "tau2.data_model.semantic_communication",
            CommunicateScorer=FakeScorer,
            CommunicateScoring=FakeScoring,
        ),
        "tau2.domains": _mod("tau2.domains"),
        "tau2.domains.retail": _mod("tau2.domains.retail"),
        "tau2.domains.retail.environment": _mod(
            "tau2.domains.retail.environment", get_environment=FakeEnv
        ),
        "tau2.evaluator": _mod("tau2.evaluator"),
        "tau2.evaluator.evaluator": _mod("tau2.evaluator.evaluator", EvaluationType=FakeEvalType),
        "tau2.orchestrator": _mod("tau2.orchestrator"),
        "tau2.orchestrator.orchestrator": _mod(
            "tau2.orchestrator.orchestrator", Orchestrator=FakeOrchestrator
        ),
        "tau2.runner": _mod("tau2.runner"),
        "tau2.runner.simulation": _mod("tau2.runner.simulation", run_simulation=fake_run_sim),
        "tau2.user": _mod("tau2.user"),
        "tau2.user.guidelines": _mod(
            "tau2.user.guidelines", simulation_guidelines=lambda *a, **k: "base guidelines"
        ),
        "tau2.user.user_simulator": _mod("tau2.user.user_simulator", UserSimulator=FakeUser),
        "src.tau_agent": _mod("src.tau_agent", TauPolicyAgent=FakeAgent),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    task = SimpleNamespace(
        id="70",
        user_scenario="exchange item",
        user_tools=None,
        evaluation_criteria=SimpleNamespace(reward_basis=["DB", "NL_ASSERTION"]),
    )
    ctx = rte.RunContext(
        split="pilot",
        small_model="qwen3:4b",
        strong_model="qwen3:14b",
        user_llm="ollama_chat/qwen3:14b",
        trace_path=tmp_path / "traces.jsonl",
    )
    sim = rte.execute_simulation(task, "adaptive", 0, ctx)
    assert sim.reward_info.reward == 1.0
    assert captured["evaluation_type"] == FakeEvalType.ALL
    assert captured["scorer"] == FakeScorer.SUBSTRING
    assert captured["user_kw"]["tools"] is None
    assert captured["user_kw"]["llm_args"]["think"] is False
    assert "###STOP###" in captured["user_kw"]["global_guidelines_override"]
    assert captured["agent_kw"]["seed"] == captured["orch_kw"]["seed"] == rte.run_seed("70", 0)
    assert captured["orch_kw"]["task"].evaluation_criteria.reward_basis == ["DB", "COMMUNICATE"]
    assert task.evaluation_criteria.reward_basis == ["DB", "NL_ASSERTION"]


def test_fetch_tau2_verify_and_errors(tmp_path):
    dest = tmp_path / "tau2-bench"
    rdir = dest / "data" / "tau2" / "domains" / config.TAU_DOMAIN
    rdir.mkdir(parents=True)
    with pytest.raises(fetch_tau2.FetchError, match="LICENSE"):
        fetch_tau2.verify(dest)
    (dest / "LICENSE").write_text("MIT", encoding="utf-8")
    with pytest.raises(fetch_tau2.FetchError, match="retail files missing"):
        fetch_tau2.verify(dest)
    (rdir / "db.json").write_text("{}", encoding="utf-8")
    (rdir / "policy.md").write_text("# policy", encoding="utf-8")
    (rdir / "tasks.json").write_text('[{"id": "0"}, {"id": "1"}]', encoding="utf-8")
    (rdir / "split_tasks.json").write_text('{"base": ["0", "1"]}', encoding="utf-8")
    counts = fetch_tau2.verify(dest)
    assert counts == {"tasks": 2, "split:base": 2}

    non_git = tmp_path / "dirty"
    non_git.mkdir()
    (non_git / "stray.txt").write_text("x", encoding="utf-8")
    with pytest.raises(fetch_tau2.FetchError, match="not a git clone"):
        fetch_tau2.ensure_checkout(non_git)


def test_main_fails_loudly_without_data(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "TAU2_DATA_DIR", tmp_path / "nope")
    rc = rte.main(
        ["--output-dir", str(tmp_path / "out"), "--trace-path", str(tmp_path / "t.jsonl")]
    )
    assert rc != 0
    assert "uv run python -m data.fetch_tau2" in capsys.readouterr().err


def test_main_rejects_bad_mode(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rte, "check_tau2_data", lambda: None)
    assert rte.main(["--modes", "bogus", "--output-dir", str(tmp_path)]) != 0
    assert "unknown routing mode" in capsys.readouterr().err


def test_check_tau2_data_passes_with_files(monkeypatch, tmp_path):
    rdir = tmp_path / "tau2" / "domains" / config.TAU_DOMAIN
    rdir.mkdir(parents=True)
    monkeypatch.setattr(config, "TAU2_DATA_DIR", tmp_path)
    with pytest.raises(rte.EvalSetupError):
        rte.check_tau2_data()
    for f in rte.RETAIL_FILES:
        (rdir / f).write_text("{}", encoding="utf-8")
    rte.check_tau2_data()


# --------------------------------------------------------------------------- end to end (mocked)


class FakeSim:
    def __init__(self, reward: float, db_match: bool | None, termination: str = "user_stop"):
        self.reward_info = SimpleNamespace(
            reward=reward,
            db_check=None if db_match is None else SimpleNamespace(db_match=db_match),
        )
        self.termination_reason = SimpleNamespace(value=termination)


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """Patch tau2-facing functions; the fake simulation writes trace lines like the agent."""
    tasks = [SimpleNamespace(id=str(i)) for i in range(3)]
    monkeypatch.setattr(rte, "load_split_tasks", lambda split: tasks)
    calls: list[tuple[str, str, int]] = []
    behavior: dict[tuple[str, str, int], object] = {}

    def fake_execute(task, mode, trial, ctx):
        calls.append((str(task.id), mode, trial))
        write_traces(
            ctx.trace_path,
            [
                make_trace(str(task.id), mode, trial, latency=100.0, tools=("get_order_details",)),
                make_trace(
                    str(task.id),
                    mode,
                    trial,
                    latency=300.0,
                    escalated=mode == "adaptive",
                    tiers=("small", "strong") if mode == "adaptive" else ("small",),
                ),
            ],
        )
        res = behavior.get((str(task.id), mode, trial))
        if isinstance(res, Exception):
            raise res
        if res is not None:
            return res
        # default: task "0" fails in always_small; everything else passes
        ok = not (str(task.id) == "0" and mode == "always_small")
        return FakeSim(1.0 if ok else 0.0, ok)

    monkeypatch.setattr(rte, "execute_simulation", fake_execute)
    return SimpleNamespace(
        calls=calls,
        behavior=behavior,
        out=tmp_path / "out",
        trace=tmp_path / "logs" / "traces.jsonl",
    )


def _run(fake_env, **kw):
    console = Console(file=io.StringIO(), width=200)
    defaults = dict(
        split="pilot",
        modes=("always_small", "adaptive"),
        num_trials=1,
        output_dir=fake_env.out,
        trace_path=fake_env.trace,
        console=console,
    )
    defaults.update(kw)
    return asyncio.run(rte.run_tau_eval(**defaults))


def test_end_to_end_mocked_run_and_resume(fake_env):
    summaries = _run(fake_env)
    assert len(fake_env.calls) == 6  # 3 tasks x 2 modes x 1 trial
    by_mode = {s.routing_mode: s for s in summaries}
    assert by_mode["always_small"].pass_at_1 == pytest.approx(2 / 3)
    assert by_mode["adaptive"].pass_at_1 == pytest.approx(1.0)
    assert by_mode["adaptive"].escalation_rate == pytest.approx(0.5)
    assert by_mode["adaptive"].strong_call_ratio == pytest.approx(1 / 3)
    assert by_mode["always_small"].strong_call_ratio == 0.0
    assert by_mode["always_small"].error_count == 0

    runs = rte.load_run_records(rte.runs_path(fake_env.out, "pilot"), "pilot")
    assert len(runs) == 6
    r = next(x for x in runs if x.task_id == "1" and x.routing_mode == "adaptive")
    assert (r.n_turns, r.n_llm_calls, r.n_strong_calls, r.n_escalations) == (2, 3, 1, 1)
    assert r.n_tool_calls == 1 and r.input_tokens == 30
    assert r.p50_turn_latency_ms == pytest.approx(200.0)
    assert r.db_match is True and r.status == "ok"

    summary = json.loads(rte.summary_path(fake_env.out, "pilot").read_text(encoding="utf-8"))
    assert summary["split"] == "pilot" and set(summary["modes"]) == {"always_small", "adaptive"}
    assert summary["config"]["small_think"] == config.TAU_SMALL_THINK
    assert summary["config"]["strong_think"] == config.TAU_STRONG_THINK
    assert summary["modes"]["adaptive"]["pass_at_1"] == pytest.approx(1.0)

    # resume: nothing is re-run, traces are not double counted, summary unchanged
    fake_env.calls.clear()
    again = _run(fake_env)
    assert fake_env.calls == []
    assert [s.model_dump() for s in again] == [s.model_dump() for s in summaries]


def test_resume_runs_only_missing_triples_and_no_resume_resets(fake_env):
    _run(fake_env, modes=("adaptive",))
    assert len(fake_env.calls) == 3
    fake_env.calls.clear()
    _run(fake_env, modes=("always_small", "adaptive"))
    assert sorted(fake_env.calls) == [
        ("0", "always_small", 0),
        ("1", "always_small", 0),
        ("2", "always_small", 0),
    ]
    fake_env.calls.clear()
    _run(fake_env, resume=False)
    assert len(fake_env.calls) == 6


def test_error_run_is_recorded_and_retried(fake_env):
    fake_env.behavior[("1", "adaptive", 0)] = RuntimeError("ollama down")
    summaries = _run(fake_env, modes=("adaptive",))
    s = summaries[0]
    assert s.error_count == 1
    assert s.pass_at_1 == pytest.approx(2 / 3)
    runs = rte.load_run_records(rte.runs_path(fake_env.out, "pilot"), "pilot")
    bad = next(x for x in runs if x.task_id == "1")
    assert bad.status == "error" and "ollama down" in (bad.error or "") and bad.reward == 0.0

    fake_env.behavior.clear()
    fake_env.calls.clear()
    summaries = _run(fake_env, modes=("adaptive",))
    assert fake_env.calls == [("1", "adaptive", 0)]  # only the failed triple is retried
    assert summaries[0].error_count == 0 and summaries[0].pass_at_1 == pytest.approx(1.0)


def test_tau2_error_termination_marks_error(fake_env):
    fake_env.behavior[("2", "adaptive", 0)] = FakeSim(0.0, None, "infrastructure_error")
    s = _run(fake_env, modes=("adaptive",))[0]
    assert s.error_count == 1
    runs = rte.load_run_records(rte.runs_path(fake_env.out, "pilot"), "pilot")
    bad = next(x for x in runs if x.task_id == "2")
    assert bad.status == "error" and bad.db_match is None
    assert bad.termination_reason == "infrastructure_error"


def test_multi_trial_and_concurrency(fake_env):
    s = _run(fake_env, modes=("always_small",), num_trials=2, max_concurrency=3)[0]
    assert len(fake_env.calls) == 6
    # task 0 fails both trials; tasks 1, 2 pass both -> pass^1 = pass^2 = 2/3
    assert s.pass_at_1 == pytest.approx(2 / 3) and s.pass_at_k == pytest.approx(2 / 3)
    assert s.num_trials == 2
    # per-triple trace slices are exact even when runs overlap
    runs = rte.load_run_records(rte.runs_path(fake_env.out, "pilot"), "pilot")
    assert all(r.n_turns == 2 for r in runs)


def test_main_end_to_end_exit_codes(monkeypatch, fake_env):
    monkeypatch.setattr(rte, "check_tau2_data", lambda: None)
    argv = [
        "--split",
        "pilot",
        "--modes",
        "adaptive",
        "--output-dir",
        str(fake_env.out),
        "--trace-path",
        str(fake_env.trace),
    ]
    assert rte.main(argv) == 0
    fake_env.behavior[("0", "adaptive", 0)] = RuntimeError("boom")
    assert rte.main([*argv, "--no-resume"]) == 1


def test_render_summary_has_no_stdout_prints(fake_env, capsys):
    _run(fake_env, modes=("adaptive",))
    assert capsys.readouterr().out == ""  # console writes to its own file here


def test_math_comb_sanity():
    assert math.comb(4, 2) == 6


def test_parser_think_flags():
    p = rte.build_parser()
    defaults = p.parse_args([])
    assert defaults.small_think is None
    assert defaults.strong_think is None
    on = p.parse_args(["--small-think", "--no-strong-think"])
    assert on.small_think is True
    assert on.strong_think is False
    off = p.parse_args(["--no-small-think", "--strong-think"])
    assert off.small_think is False
    assert off.strong_think is True
