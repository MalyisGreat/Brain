from __future__ import annotations

from benchmark_suite.architecture_adapters import ArchitectureSpec as SuiteArchitectureSpec
from benchmark_suite.architecture_adapters import build_architecture, get_architecture_specs
from benchmark_suite.suite_tasks import SuiteTaskSpec, get_task_specs


def build_suite_architecture(model_name: str, task_name_or_spec: str | SuiteTaskSpec) -> SuiteArchitectureSpec:
    task_spec = task_name_or_spec if isinstance(task_name_or_spec, SuiteTaskSpec) else get_task_specs()[task_name_or_spec]
    return build_architecture(model_name, task_spec)


def get_suite_specs(task_name_or_spec: str | SuiteTaskSpec):
    task_spec = task_name_or_spec if isinstance(task_name_or_spec, SuiteTaskSpec) else get_task_specs()[task_name_or_spec]
    return get_architecture_specs(task_spec)


__all__ = ["SuiteArchitectureSpec", "build_suite_architecture", "get_suite_specs"]
