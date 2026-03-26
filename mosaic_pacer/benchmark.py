from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.suite_tasks import DEFAULT_TASK_SPECS, get_task_specs
from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark

from mosaic_pacer.mosaic_pacer_model import MosaicPacerSequenceModel
from mosaic_pacer.suite_adapter import build_suite_model


TASK_ALIASES = {
    "phase_context": "phase_context_binding_v2",
    "async_multimodal": "async_multimodal_binding_v1",
    "role_completion": "relational_role_completion_v1",
}


def _resolve_task_name(task_name: str) -> str:
    return TASK_ALIASES.get(task_name, task_name)


def _resolve_task_root(suite_root: Path, task_name: str) -> Path:
    canonical = _resolve_task_name(task_name)
    for parent in ("data", "tasks"):
        candidate = suite_root / parent / canonical
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find materialized task root for {canonical} under {suite_root}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _count_params(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _regularizer(output: Any):
    if not isinstance(output, dict):
        return 0.0
    penalty = 0.0
    event_rate = output.get("event_rate")
    coherence = output.get("coherence")
    router_sparsity = output.get("router_sparsity")
    if isinstance(event_rate, torch.Tensor):
        penalty = penalty + (0.0025 * event_rate)
    if isinstance(coherence, torch.Tensor):
        penalty = penalty + (0.0010 * (1.0 - coherence.clamp(0.0, 1.0)))
    if isinstance(router_sparsity, torch.Tensor):
        penalty = penalty + (0.0005 * (1.0 - router_sparsity.clamp(0.0, 1.0)))
    return penalty


def _build_model(task_name: str, input_dim: int, context_dim: int, args: argparse.Namespace) -> torch.nn.Module:
    if (
        args.hidden_size is None
        and args.num_lobes is None
        and args.cells_per_lobe is None
        and args.workspace_slots is None
    ):
        return build_suite_model(task_name, input_dim, context_dim)

    default_model = build_suite_model(task_name, input_dim, context_dim)
    assert isinstance(default_model, MosaicPacerSequenceModel)
    return MosaicPacerSequenceModel(
        input_size=input_dim,
        context_size=context_dim,
        hidden_size=args.hidden_size or default_model.hidden_size,
        num_lobes=args.num_lobes or default_model.num_lobes,
        cells_per_lobe=args.cells_per_lobe or default_model.cells_per_lobe,
        workspace_slots=args.workspace_slots or default_model.workspace_slots,
    )


def _row_from_summary(task_name: str, seed: int, model: torch.nn.Module, summary: Any) -> dict[str, Any]:
    payload = asdict(summary)
    aux = payload.get("aux_metrics", {})
    return {
        "task": task_name,
        "seed": seed,
        "params": _count_params(model),
        "best_epoch": payload["best_epoch"],
        "val_loss": payload["val_loss"],
        "val_accuracy": payload["val_accuracy"],
        "test_loss": payload["test_loss"],
        "test_accuracy": payload["test_accuracy"],
        "event_rate": aux.get("event_rate"),
        "active_fraction": aux.get("active_fraction"),
        "coherence": aux.get("coherence"),
        "coherence_gate": aux.get("coherence_gate"),
        "router_sparsity": aux.get("router_sparsity"),
        "workspace_norm": aux.get("workspace_norm"),
        "runtime_sec": payload["runtime_sec"],
        "manifest_sha256": payload["manifest_sha256"],
    }


def _aggregate(rows: list[dict[str, Any]], task_names: list[str]) -> dict[str, Any]:
    task_metrics: dict[str, Any] = {}
    task_means: list[float] = []
    for task_name in task_names:
        task_rows = [row for row in rows if row["task"] == task_name]
        if not task_rows:
            continue
        mean_test_accuracy = sum(float(row["test_accuracy"]) for row in task_rows) / len(task_rows)
        mean_val_accuracy = sum(float(row["val_accuracy"]) for row in task_rows) / len(task_rows)
        mean_runtime = sum(float(row["runtime_sec"]) for row in task_rows) / len(task_rows)
        mean_params = sum(float(row["params"]) for row in task_rows) / len(task_rows)
        task_metrics[task_name] = {
            "runs": len(task_rows),
            "mean_test_accuracy": mean_test_accuracy,
            "mean_val_accuracy": mean_val_accuracy,
            "mean_runtime_sec": mean_runtime,
            "mean_params": mean_params,
        }
        task_means.append(mean_test_accuracy)
    mean_test_accuracy = sum(task_means) / len(task_means) if task_means else 0.0
    return {
        "suite_name": "mosaic_pacer_smoke",
        "tasks": task_metrics,
        "mean_test_accuracy": mean_test_accuracy,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        default="suite",
        choices=sorted(
            {
                "suite",
                "phase_context",
                "async_multimodal",
                "role_completion",
                *(spec.name for spec in DEFAULT_TASK_SPECS),
            }
        ),
    )
    parser.add_argument("--suite-root", default=str(PROJECT_ROOT / "benchmark_suite"))
    parser.add_argument("--output-dir", default=str(ROOT / "smoke_out"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-lobes", type=int, default=None)
    parser.add_argument("--cells-per-lobe", type=int, default=None)
    parser.add_argument("--workspace-slots", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite_root = Path(args.suite_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    available_specs = get_task_specs()
    task_names = (
        [_resolve_task_name(spec.name) for spec in DEFAULT_TASK_SPECS]
        if args.task == "suite"
        else [_resolve_task_name(args.task)]
    )
    rows: list[dict[str, Any]] = []

    for task_name in task_names:
        spec = available_specs[task_name]
        task_root = _resolve_task_root(suite_root, task_name)
        task_dir = output_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            model = _build_model(task_name, spec.input_dim, spec.context_dim, args)
            summary = run_binary_benchmark(
                model,
                config=BenchmarkRunConfig(
                    benchmark_root=task_root,
                    output_dir=task_dir,
                    seed=seed,
                    device=args.device,
                    epochs=args.epochs,
                    train_batch_size=args.train_batch_size,
                    eval_batch_size=args.eval_batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    max_train_batches=args.max_train_batches,
                    max_eval_batches=args.max_eval_batches,
                ),
                regularizer_fn=_regularizer,
            )
            row = _row_from_summary(task_name, seed, model, summary)
            rows.append(row)
            result_path = task_dir / f"mosaic_pacer_seed{seed}.json"
            result_path.write_text(json.dumps(row, indent=2), encoding="utf-8")

    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_csv(output_dir / "summary.csv", rows)

    if args.task == "suite":
        suite_summary = _aggregate(rows, task_names)
        (output_dir / "suite_summary.json").write_text(json.dumps(suite_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
