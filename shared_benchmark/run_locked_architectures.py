from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

try:
    from .architecture_adapters import build_architecture, get_architecture_specs
    from .harness import BenchmarkRunConfig, run_binary_benchmark, verify_locked_artifacts
except ImportError:
    from architecture_adapters import build_architecture, get_architecture_specs
    from harness import BenchmarkRunConfig, run_binary_benchmark, verify_locked_artifacts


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


def _aggregate_model_runs(model_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["val_loss", "val_accuracy", "test_loss", "test_accuracy", "runtime_sec"]
    optional_keys = ["event_rate", "active_fraction", "mask_sparsity", "effective_weight_sparsity"]
    aggregate: dict[str, Any] = {
        "model": model_name,
        "params": rows[0]["params"],
        "seeds": [row["seed"] for row in rows],
    }
    for key in keys:
        values = torch.tensor([float(row[key]) for row in rows], dtype=torch.float32)
        aggregate[f"mean_{key}"] = float(values.mean().item())
        aggregate[f"std_{key}"] = float(values.std(unbiased=False).item())
    for key in optional_keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            tensor = torch.tensor(values, dtype=torch.float32)
            aggregate[f"mean_{key}"] = float(tensor.mean().item())
            aggregate[f"std_{key}"] = float(tensor.std(unbiased=False).item())
    aggregate["manifest_sha256"] = rows[0]["manifest_sha256"]
    aggregate["split_sha256"] = rows[0]["split_sha256"]
    return aggregate


def _summary_row(model_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    row = {
        "model": model_name,
        "seed": payload["seed"],
        "params": payload["params"],
        "best_epoch": payload["best_epoch"],
        "val_loss": payload["val_loss"],
        "val_accuracy": payload["val_accuracy"],
        "test_loss": payload["test_loss"],
        "test_accuracy": payload["test_accuracy"],
        "runtime_sec": payload["runtime_sec"],
        "manifest_sha256": payload["manifest_sha256"],
        "split_sha256": payload["split_sha256"],
    }
    aux = payload.get("aux_metrics", {})
    for key in ("event_rate", "active_fraction", "mask_sparsity", "effective_weight_sparsity"):
        row[key] = aux.get(key)
    return row


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model",
        "seed",
        "params",
        "best_epoch",
        "val_loss",
        "val_accuracy",
        "test_loss",
        "test_accuracy",
        "event_rate",
        "active_fraction",
        "mask_sparsity",
        "effective_weight_sparsity",
        "runtime_sec",
        "manifest_sha256",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\shared_benchmark\\unified_runs")
    parser.add_argument("--models", nargs="+", default=["pacdr", "cgwp", "prdbn", "hybrid_rdn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    args = parser.parse_args()

    benchmark_root = Path(args.benchmark_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    verification = verify_locked_artifacts(benchmark_root)

    run_rows: list[dict[str, Any]] = []
    for model_name in args.models:
        spec = build_architecture(model_name)
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        regularizer = _make_regularizer(spec.regularizer_scale, spec.regularizer_key)
        for seed in args.seeds:
            summary = run_binary_benchmark(
                spec.build_model(),
                config=BenchmarkRunConfig(
                    benchmark_root=benchmark_root,
                    output_dir=model_dir,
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
            payload_path = model_dir / f"{model_name}_seed{seed}.json"
            payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            run_rows.append(_summary_row(model_name, payload))

    aggregates = []
    for model_name in args.models:
        rows = [row for row in run_rows if row["model"] == model_name]
        aggregates.append(_aggregate_model_runs(model_name, rows))

    summary = {
        "benchmark_name": verification["benchmark_name"],
        "manifest_sha256": verification["manifest_sha256"],
        "split_sha256": {name: entry["sha256"] for name, entry in verification["splits"].items()},
        "models": args.models,
        "seeds": args.seeds,
        "runs": run_rows,
        "aggregates": aggregates,
        "invocation": {
            "epochs": args.epochs,
            "train_batch_size": args.train_batch_size,
            "eval_batch_size": args.eval_batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "device": args.device,
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_summary_csv(output_dir / "summary.csv", run_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

