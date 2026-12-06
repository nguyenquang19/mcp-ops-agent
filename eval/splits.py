"""Deterministic tau2-bench retail split: 50 tasks = 15 dev + 35 test; pilot = dev[:5].

The split depends only on the sorted task ids and `config.TAU_SPLIT_SEED`, so it is
reproducible across machines and runs. It is never stored: recompute with
`build_retail_splits`.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence

from src import config
from src.schemas import TauSplit


def setup_tau2_env() -> None:
    """Point tau2 / LiteLLM at our data dir. Must run before importing `tau2` / `litellm`."""
    os.environ.setdefault("TAU2_DATA_DIR", str(config.TAU2_DATA_DIR))
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


setup_tau2_env()


def _sorted_ids(all_task_ids: Sequence[str]) -> list[str]:
    ids = [str(t) for t in all_task_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("all_task_ids contains duplicates")
    if ids and all(t.isdigit() for t in ids):
        return sorted(ids, key=int)
    return sorted(ids)


def build_retail_splits(
    all_task_ids: Sequence[str],
    *,
    seed: int = config.TAU_SPLIT_SEED,
    total_tasks: int = config.TAU_TOTAL_TASKS,
    dev_size: int = config.TAU_DEV_SIZE,
    test_size: int = config.TAU_TEST_SIZE,
    pilot_size: int = config.TAU_PILOT_SIZE,
) -> dict[TauSplit, list[str]]:
    """Return `{"pilot": [...], "dev": [...], "test": [...]}` (pilot is a prefix of dev)."""
    if dev_size + test_size != total_tasks:
        raise ValueError(f"dev_size + test_size ({dev_size + test_size}) != total_tasks")
    if pilot_size > dev_size:
        raise ValueError(f"pilot_size {pilot_size} > dev_size {dev_size}")
    ids = _sorted_ids(all_task_ids)
    if len(ids) < total_tasks:
        raise ValueError(f"need at least {total_tasks} tasks, got {len(ids)}")

    rng = random.Random(seed)
    rng.shuffle(ids)
    chosen = ids[:total_tasks]
    dev = chosen[:dev_size]
    test = chosen[dev_size:]
    pilot = dev[:pilot_size]

    assert not set(dev) & set(test), "dev and test overlap"
    assert len(dev) == dev_size and len(test) == test_size
    assert set(pilot) <= set(dev) and len(pilot) == pilot_size
    return {"pilot": pilot, "dev": dev, "test": test}


def load_all_task_ids(task_split_name: str = config.TAU_TASK_SPLIT) -> list[str]:
    """All retail task ids of tau2 split `task_split_name` (requires fetched tau2 data)."""
    setup_tau2_env()
    from tau2.domains.retail.environment import get_tasks

    return [str(t.id) for t in get_tasks(task_split_name)]


def get_split_task_ids(
    split: TauSplit, *, task_split_name: str = config.TAU_TASK_SPLIT
) -> list[str]:
    """Task ids of `split` (pilot | dev | test) of the locked retail split."""
    splits = build_retail_splits(load_all_task_ids(task_split_name))
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(splits)}")
    return list(splits[split])
