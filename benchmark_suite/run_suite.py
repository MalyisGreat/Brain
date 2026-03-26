from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.architecture_adapters import build_architecture
from benchmark_suite.suite_tasks import DEFAULT_TASK_SPECS, SuiteTaskSpec, get_task_specs, materialize_suite

from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark


def _make_regularizer(scale: float, key: str):
    if scale <= 0.0:
        return None

    def regularizer(output: Any):
        if not isinstance(output, dict) or key not in output:
            return 0.0
        value = output[key]
        if isinstance(value, torch.Tensor):
            return scale * value
        return scale * float(value)

    return regularizer


def _load_suite_manifest(suite_root: Path) -> dict[str, Any]:
    return materialize_suite(suite_root)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _row_from_summary(task_name: str, model_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    aux = payload.get("aux_metrics", {})
    return {
        "task": task_name,
        "model": model_name,
        "seed": payload["seed"],
        "params": payload["params"],
        "best_epoch": payload["best_epoch"],
        "val_loss": payload["val_loss"],
        "val_accuracy": payload["val_accuracy"],
        "test_loss": payload["test_loss"],
        "test_accuracy": payload["test_accuracy"],
        "event_rate": aux.get("event_rate"),
        "active_fraction": aux.get("active_fraction"),
        "mask_sparsity": aux.get("mask_sparsity"),
        "effective_weight_sparsity": aux.get("effective_weight_sparsity"),
        "runtime_sec": payload["runtime_sec"],
        "manifest_sha256": payload["manifest_sha256"],
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)

    task_rankings: dict[str, dict[str, int]] = {}
    task_means: dict[tuple[str, str], float] = {}
    for task_name in sorted({row["task"] for row in rows}):
        model_scores: list[tuple[str, float]] = []
        for model_name in sorted({row["model"] for row in rows if row["task"] == task_name}):
            model_rows = [row for row in rows if row["task"] == task_name and row["model"] == model_name]
            mean_score = sum(float(row["test_accuracy"]) for row in model_rows) / len(model_rows)
            task_means[(task_name, model_name)] = mean_score
            model_scores.append((model_name, mean_score))
        model_scores.sort(key=lambda item: item[1], reverse=True)
        task_rankings[task_name] = {model_name: rank for rank, (model_name, _) in enumerate(model_scores, start=1)}

    baseline_rows = grouped.get("gru", [])
    baseline_mean = (
        sum(float(row["test_accuracy"]) for row in baseline_rows) / len(baseline_rows)
        if baseline_rows
        else None
    )

    aggregates: list[dict[str, Any]] = []
    for model_name, model_rows in grouped.items():
        test_values = torch.tensor([float(row["test_accuracy"]) for row in model_rows], dtype=torch.float32)
        val_values = torch.tensor([float(row["val_accuracy"]) for row in model_rows], dtype=torch.float32)
        runtime_values = torch.tensor([float(row["runtime_sec"]) for row in model_rows], dtype=torch.float32)
        ranks = [task_rankings[row["task"]][model_name] for row in model_rows]
        task_wins = sum(1 for task_name in task_rankings if task_rankings[task_name].get(model_name) == 1)
        aggregates.append(
            {
                "model": model_name,
                "runs": len(model_rows),
                "tasks": sorted({row["task"] for row in model_rows}),
                "mean_test_accuracy": float(test_values.mean().item()),
                "std_test_accuracy": float(test_values.std(unbiased=False).item()),
                "mean_val_accuracy": float(val_values.mean().item()),
                "mean_runtime_sec": float(runtime_values.mean().item()),
                "mean_params": float(torch.tensor([float(row["params"]) for row in model_rows]).mean().item()),
                "mean_rank": float(torch.tensor(ranks, dtype=torch.float32).mean().item()),
                "task_wins": task_wins,
                "delta_vs_gru_mean_test_accuracy": (
                    float(test_values.mean().item()) - baseline_mean if baseline_mean is not None else None
                ),
            }
        )
    aggregates.sort(key=lambda row: row["mean_test_accuracy"], reverse=True)
    return aggregates


def _aggregate_by_task(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    task_groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        task_groups.setdefault(row["task"], []).append(row)

    task_aggregates: list[dict[str, Any]] = []
    for task_name, task_rows in task_groups.items():
        model_groups: dict[str, list[dict[str, Any]]] = {}
        for row in task_rows:
            model_groups.setdefault(row["model"], []).append(row)

        rankings: list[dict[str, Any]] = []
        for model_name, model_rows in model_groups.items():
            test_values = torch.tensor([float(row["test_accuracy"]) for row in model_rows], dtype=torch.float32)
            val_values = torch.tensor([float(row["val_accuracy"]) for row in model_rows], dtype=torch.float32)
            runtime_values = torch.tensor([float(row["runtime_sec"]) for row in model_rows], dtype=torch.float32)
            rankings.append(
                {
                    "model": model_name,
                    "runs": len(model_rows),
                    "mean_test_accuracy": float(test_values.mean().item()),
                    "std_test_accuracy": float(test_values.std(unbiased=False).item()),
                    "mean_val_accuracy": float(val_values.mean().item()),
                    "mean_runtime_sec": float(runtime_values.mean().item()),
                    "mean_params": float(torch.tensor([float(row["params"]) for row in model_rows]).mean().item()),
                }
            )
        rankings.sort(key=lambda row: row["mean_test_accuracy"], reverse=True)
        task_aggregates.append(
            {
                "task": task_name,
                "winner": rankings[0]["model"],
                "rankings": rankings,
            }
        )
    task_aggregates.sort(key=lambda row: row["task"])
    return task_aggregates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "runs"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"],
    )
    parser.add_argument("--tasks", nargs="+", default=[spec.name for spec in DEFAULT_TASK_SPECS])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    args = parser.parse_args()

    suite_root = Path(args.suite_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _load_suite_manifest(suite_root)
    task_specs = get_task_specs()

    rows: list[dict[str, Any]] = []
    for task_name in args.tasks:
        task_spec = task_specs[task_name]
        task_root = suite_root / "data" / task_name
        for model_name in args.models:
            arch_spec = build_architecture(model_name, task_spec)
            regularizer = _make_regularizer(arch_spec.regularizer_scale, arch_spec.regularizer_key)
            for seed in args.seeds:
                run_dir = output_dir / task_name / model_name
                run_dir.mkdir(parents=True, exist_ok=True)
                summary = run_binary_benchmark(
                    arch_spec.build_model(),
                    config=BenchmarkRunConfig(
                        benchmark_root=task_root,
                        output_dir=run_dir,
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
                    regularizer_fn=regularizer,
                )
                payload = asdict(summary)
                row = _row_from_summary(task_name, model_name, payload)
                rows.append(row)
                json_path = run_dir / f"{model_name}_seed{seed}.json"
                json_path.write_text(json.dumps({"task": task_name, "model": model_name, **payload}, indent=2), encoding="utf-8")

    aggregates = _aggregate(rows)
    summary = {
        "suite_name": "resonant_moonshot_suite_v2",
        "tasks": args.tasks,
        "models": args.models,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "rows": rows,
        "aggregates": aggregates,
        "task_aggregates": _aggregate_by_task(rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output_dir / "summary.csv", rows)


if __name__ == "__main__":
    main()
