from __future__ import annotations

from pathlib import Path

from benchmark_suite.suite_tasks import DEFAULT_TASK_SPECS, SuiteTaskSpec, get_task_specs, materialize_suite


SUITE_TASKS = get_task_specs()
SUITE_TASK_SPECS = SUITE_TASKS


def ensure_suite_materialized(suite_root: Path, force: bool = False):
    suite_root = Path(suite_root)
    specs = tuple(SUITE_TASKS.values())
    materialize_suite(suite_root, specs=specs)
    return {name: suite_root / "data" / name for name in SUITE_TASKS}


def prepare_suite(suite_root: Path, force: bool = False) -> Path:
    ensure_suite_materialized(suite_root, force=force)
    return Path(suite_root) / "data"


def get_task_root(task_name: str, suite_root: Path) -> Path:
    return Path(suite_root) / "data" / task_name


__all__ = [
    "DEFAULT_TASK_SPECS",
    "SUITE_TASKS",
    "SUITE_TASK_SPECS",
    "SuiteTaskSpec",
    "ensure_suite_materialized",
    "get_task_root",
    "prepare_suite",
]
