from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.run_suite import _aggregate
from benchmark_suite.suite_tasks import SuiteTaskSpec, materialize_suite
from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark

import torch
from torch import nn


class TinyBaseline(nn.Module):
    def __init__(self, input_dim: int, context_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim + context_dim, 16)
        self.head = nn.Linear(16, 1)

    def forward(self, x, context):
        ctx = context.unsqueeze(1).expand(-1, x.shape[1], -1)
        hidden = torch.tanh(self.encoder(torch.cat([x, ctx], dim=-1)))
        pooled = hidden.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def test_materialize_suite(tmp_path: Path) -> None:
    specs = (
        SuiteTaskSpec("local_motif_control_v1", family="control", description="control", train_size=16, val_size=8, test_size=8),
        SuiteTaskSpec("phase_context_binding_v2", family="temporal_phase", description="phase", train_size=16, val_size=8, test_size=8),
        SuiteTaskSpec("relational_role_completion_v1", family="relational_roles", description="roles", train_size=16, val_size=8, test_size=8),
    )
    manifest = materialize_suite(tmp_path, specs=specs)
    assert manifest["suite_name"] == "resonant_moonshot_suite_v2"
    for task_entry in manifest["tasks"]:
        task_root = Path(task_entry["task_root"])
        assert (task_root / "manifest.json").exists()
        assert (task_root / "splits" / "train.pt").exists()


def test_run_binary_benchmark_on_suite_task(tmp_path: Path) -> None:
    spec = SuiteTaskSpec("phase_context_binding_v2", family="temporal_phase", description="phase", train_size=24, val_size=8, test_size=8)
    materialize_suite(tmp_path, specs=(spec,))
    task_root = tmp_path / "data" / spec.name
    model = TinyBaseline(input_dim=spec.input_dim, context_dim=spec.context_dim)
    summary = run_binary_benchmark(
        model,
        config=BenchmarkRunConfig(
            benchmark_root=task_root,
            output_dir=tmp_path / "run",
            epochs=1,
            train_batch_size=8,
            eval_batch_size=8,
            device="cpu",
            max_train_batches=2,
            max_eval_batches=1,
        ),
    )
    assert summary.benchmark_name == spec.name
    assert 0.0 <= summary.test_accuracy <= 1.0
    assert summary.params > 0


def test_aggregate_rows() -> None:
    rows = [
        {"task": "a", "model": "x", "test_accuracy": 0.6, "val_accuracy": 0.5, "runtime_sec": 1.0, "params": 10},
        {"task": "b", "model": "x", "test_accuracy": 0.8, "val_accuracy": 0.7, "runtime_sec": 2.0, "params": 10},
        {"task": "a", "model": "y", "test_accuracy": 0.4, "val_accuracy": 0.4, "runtime_sec": 1.5, "params": 12},
    ]
    aggregates = _aggregate(rows)
    assert aggregates[0]["model"] == "x"
    assert abs(aggregates[0]["mean_test_accuracy"] - 0.7) < 1e-6
