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

from language_benchmark.language_models import TextArchitectureWrapper, get_language_architecture_specs
from language_benchmark.language_tasks import TASK_SPECS
from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark


def _load_suite_manifest(root: Path) -> dict[str, Any]:
    manifest_path = root / "suite_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Language suite manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_metadata_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _predict_logits(
    model: TextArchitectureWrapper,
    *,
    split_path: Path,
    device: str,
    batch_size: int,
) -> list[float]:
    payload = torch.load(split_path, map_location="cpu")
    x = payload["x"]
    context = payload["context"]
    logits: list[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, int(x.shape[0]), batch_size):
            batch_x = x[start : start + batch_size].to(device)
            batch_context = context[start : start + batch_size].to(device)
            output = model(batch_x, batch_context)
            if isinstance(output, dict):
                batch_logits = output["logits"]
            else:
                batch_logits = output
            logits.extend(float(value) for value in batch_logits.reshape(-1).detach().cpu().tolist())
    return logits


def _compute_group_metrics(logits: list[float], metadata_rows: list[dict[str, Any]]) -> dict[str, float]:
    grouped: dict[str, list[tuple[float, int]]] = {}
    for logit, row in zip(logits, metadata_rows):
        grouped.setdefault(str(row["source_id"]), []).append((float(logit), int(row["label"])))

    if not grouped:
        return {"group_hit_at_1": 0.0, "group_mrr": 0.0, "group_margin": 0.0, "group_count": 0.0}

    hits = 0.0
    reciprocal_ranks = 0.0
    margins: list[float] = []
    for items in grouped.values():
        ranked = sorted(items, key=lambda item: item[0], reverse=True)
        if ranked[0][1] == 1:
            hits += 1.0
        positive_rank = None
        positive_logits = [score for score, label in ranked if label == 1]
        negative_logits = [score for score, label in ranked if label == 0]
        for rank, (_, label) in enumerate(ranked, start=1):
            if label == 1:
                positive_rank = rank
                break
        if positive_rank is not None:
            reciprocal_ranks += 1.0 / float(positive_rank)
        if positive_logits:
            max_positive = max(positive_logits)
            max_negative = max(negative_logits) if negative_logits else 0.0
            margins.append(max_positive - max_negative)

    group_count = float(len(grouped))
    return {
        "group_hit_at_1": hits / group_count,
        "group_mrr": reciprocal_ranks / group_count,
        "group_margin": (sum(margins) / len(margins)) if margins else 0.0,
        "group_count": group_count,
    }


def _row_from_summary(
    task_name: str,
    model_name: str,
    model: TextArchitectureWrapper,
    payload: dict[str, Any],
    *,
    val_group_metrics: dict[str, float],
    test_group_metrics: dict[str, float],
) -> dict[str, Any]:
    aux = payload.get("aux_metrics", {})
    return {
        "task": task_name,
        "model": model_name,
        "seed": payload["seed"],
        "total_params": payload["params"],
        "core_params": model.count_core_parameters(),
        "embedding_params": model.count_embedding_parameters(),
        "best_epoch": payload["best_epoch"],
        "val_loss": payload["val_loss"],
        "val_accuracy": payload["val_accuracy"],
        "test_loss": payload["test_loss"],
        "test_accuracy": payload["test_accuracy"],
        "test_balanced_accuracy": aux.get("balanced_accuracy"),
        "test_precision": aux.get("precision"),
        "test_recall": aux.get("recall"),
        "test_f1": aux.get("f1"),
        "test_positive_rate": aux.get("positive_rate"),
        "val_group_hit_at_1": val_group_metrics.get("group_hit_at_1"),
        "val_group_mrr": val_group_metrics.get("group_mrr"),
        "val_group_margin": val_group_metrics.get("group_margin"),
        "test_group_hit_at_1": test_group_metrics.get("group_hit_at_1"),
        "test_group_mrr": test_group_metrics.get("group_mrr"),
        "test_group_margin": test_group_metrics.get("group_margin"),
        "test_group_count": test_group_metrics.get("group_count"),
        "generalization_gap": payload["val_accuracy"] - payload["test_accuracy"],
        "event_rate": aux.get("event_rate"),
        "active_fraction": aux.get("active_fraction"),
        "runtime_sec": payload["runtime_sec"],
        "manifest_sha256": payload["manifest_sha256"],
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)
    aggregates: list[dict[str, Any]] = []
    for model_name, model_rows in grouped.items():
        test_values = torch.tensor([float(row["test_accuracy"]) for row in model_rows], dtype=torch.float32)
        val_values = torch.tensor([float(row["val_accuracy"]) for row in model_rows], dtype=torch.float32)
        runtime_values = torch.tensor([float(row["runtime_sec"]) for row in model_rows], dtype=torch.float32)
        balanced_values = torch.tensor([float(row["test_balanced_accuracy"]) for row in model_rows], dtype=torch.float32)
        f1_values = torch.tensor([float(row["test_f1"]) for row in model_rows], dtype=torch.float32)
        group_hit_values = torch.tensor([float(row["test_group_hit_at_1"]) for row in model_rows], dtype=torch.float32)
        group_mrr_values = torch.tensor([float(row["test_group_mrr"]) for row in model_rows], dtype=torch.float32)
        aggregates.append(
            {
                "model": model_name,
                "runs": len(model_rows),
                "tasks": sorted({row["task"] for row in model_rows}),
                "mean_test_accuracy": float(test_values.mean().item()),
                "std_test_accuracy": float(test_values.std(unbiased=False).item()),
                "mean_test_balanced_accuracy": float(balanced_values.mean().item()),
                "mean_test_f1": float(f1_values.mean().item()),
                "mean_test_group_hit_at_1": float(group_hit_values.mean().item()),
                "mean_test_group_mrr": float(group_mrr_values.mean().item()),
                "mean_val_accuracy": float(val_values.mean().item()),
                "mean_runtime_sec": float(runtime_values.mean().item()),
                "mean_total_params": float(torch.tensor([float(row["total_params"]) for row in model_rows]).mean().item()),
                "mean_core_params": float(torch.tensor([float(row["core_params"]) for row in model_rows]).mean().item()),
            }
        )
    aggregates.sort(key=lambda row: (row["mean_test_group_hit_at_1"], row["mean_test_group_mrr"], row["mean_test_balanced_accuracy"]), reverse=True)
    return aggregates


def _aggregate_by_task(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        tasks.setdefault(row["task"], []).append(row)
    task_aggregates: list[dict[str, Any]] = []
    for task_name, task_rows in tasks.items():
        by_model: dict[str, list[dict[str, Any]]] = {}
        for row in task_rows:
            by_model.setdefault(row["model"], []).append(row)
        rankings = []
        for model_name, model_rows in by_model.items():
            test_values = torch.tensor([float(row["test_accuracy"]) for row in model_rows], dtype=torch.float32)
            rankings.append(
                {
                    "model": model_name,
                    "runs": len(model_rows),
                    "mean_test_accuracy": float(test_values.mean().item()),
                    "std_test_accuracy": float(test_values.std(unbiased=False).item()),
                    "mean_test_balanced_accuracy": float(torch.tensor([float(row["test_balanced_accuracy"]) for row in model_rows], dtype=torch.float32).mean().item()),
                    "mean_test_f1": float(torch.tensor([float(row["test_f1"]) for row in model_rows], dtype=torch.float32).mean().item()),
                    "mean_test_group_hit_at_1": float(torch.tensor([float(row["test_group_hit_at_1"]) for row in model_rows], dtype=torch.float32).mean().item()),
                    "mean_test_group_mrr": float(torch.tensor([float(row["test_group_mrr"]) for row in model_rows], dtype=torch.float32).mean().item()),
                }
            )
        rankings.sort(key=lambda row: (row["mean_test_group_hit_at_1"], row["mean_test_group_mrr"], row["mean_test_balanced_accuracy"]), reverse=True)
        task_aggregates.append({"task": task_name, "winner": rankings[0]["model"], "rankings": rankings})
    task_aggregates.sort(key=lambda row: row["task"])
    return task_aggregates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "runs"))
    parser.add_argument("--models", nargs="+", default=["gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"])
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--embed-dim", type=int, default=48)
    parser.add_argument("--selection-metric", default="val_balanced_accuracy")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_suite_manifest(root)
    specs = get_language_architecture_specs(
        vocab_size=int(manifest["vocab_size"]),
        context_dim=int(manifest["context_dim"]),
        max_seq_len=int(manifest["max_seq_len"]),
        embed_dim=args.embed_dim,
        architectures=args.models,
    )

    rows: list[dict[str, Any]] = []
    for task_name in args.tasks:
        task_root = root / "data" / task_name
        for model_name in args.models:
            spec = specs[model_name]
            regularizer = _make_regularizer(spec.regularizer_scale, spec.regularizer_key)
            for seed in args.seeds:
                run_dir = output_dir / task_name / model_name
                run_dir.mkdir(parents=True, exist_ok=True)
                model = spec.build_model()
                summary = run_binary_benchmark(
                    model,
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
                        selection_metric=args.selection_metric,
                        max_train_batches=args.max_train_batches,
                        max_eval_batches=args.max_eval_batches,
                    ),
                    regularizer_fn=regularizer,
                )
                payload = asdict(summary)
                val_logits = _predict_logits(
                    model,
                    split_path=task_root / "splits" / "val.pt",
                    device=args.device,
                    batch_size=args.eval_batch_size,
                )
                test_logits = _predict_logits(
                    model,
                    split_path=task_root / "splits" / "test.pt",
                    device=args.device,
                    batch_size=args.eval_batch_size,
                )
                val_group_metrics = _compute_group_metrics(val_logits, _load_metadata_rows(task_root / "val_metadata.jsonl"))
                test_group_metrics = _compute_group_metrics(test_logits, _load_metadata_rows(task_root / "test_metadata.jsonl"))
                row = _row_from_summary(
                    task_name,
                    model_name,
                    model,
                    payload,
                    val_group_metrics=val_group_metrics,
                    test_group_metrics=test_group_metrics,
                )
                rows.append(row)
                (run_dir / f"{model_name}_seed{seed}.json").write_text(
                    json.dumps(
                        {
                            "task": task_name,
                            "model": model_name,
                            **payload,
                            "val_group_metrics": val_group_metrics,
                            "test_group_metrics": test_group_metrics,
                            "row": row,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    summary = {
        "suite_name": "handwritten_language_suite_v1",
        "tasks": args.tasks,
        "models": args.models,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "rows": rows,
        "aggregates": _aggregate(rows),
        "task_aggregates": _aggregate_by_task(rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output_dir / "summary.csv", rows)


if __name__ == "__main__":
    main()
