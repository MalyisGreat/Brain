from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in {None, ""}:
    PACKAGE_ROOT = Path(__file__).resolve().parent
    if str(PACKAGE_ROOT.parent) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT.parent))
    from rhm_memory.rhm_model import ResonantHypergraphMemoryModel, VALID_VARIANTS
    from rhm_memory.synthetic_completion import CompletionTaskConfig, feature_sizes, generate_completion_split
    from rhm_memory.suite_adapter import build_suite_model
else:
    from .rhm_model import ResonantHypergraphMemoryModel, VALID_VARIANTS
    from .synthetic_completion import CompletionTaskConfig, feature_sizes, generate_completion_split
    from .suite_adapter import build_suite_model


@dataclass
class CompletionRunSummary:
    dataset: str
    variant: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    event_rate: float
    active_fraction: float
    mask_sparsity: float
    runtime_sec: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_local_model(
    *,
    input_size: int,
    context_size: int,
    variant: str,
    hidden_size: int,
    num_cells: int,
    num_bands: int,
) -> ResonantHypergraphMemoryModel:
    return ResonantHypergraphMemoryModel(
        input_size=input_size,
        context_size=context_size,
        hidden_size=hidden_size,
        num_cells=num_cells,
        num_bands=num_bands,
        variant=variant,
    )


def _make_loader(x: Tensor, context: Tensor, y: Tensor, *, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(x.cpu(), context.cpu(), y.cpu())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _unpack_model_output(output: Tensor | dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
    if isinstance(output, Tensor):
        return output.reshape(-1), {}
    logits = output["logits"].reshape(-1)
    aux = {key: value for key, value in output.items() if key != "logits"}
    return logits, aux


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, *, device: str) -> dict[str, float]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_items = 0
    aux_totals = {"event_rate": 0.0, "active_fraction": 0.0, "mask_sparsity": 0.0}

    for x_batch, context_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        context_batch = context_batch.to(device)
        y_batch = y_batch.to(device)

        logits, aux = _unpack_model_output(model(x_batch, context_batch))
        targets = y_batch.reshape_as(logits)
        loss = criterion(logits, targets)
        predictions = (torch.sigmoid(logits) >= 0.5).float()

        batch_items = int(targets.numel())
        total_loss += float(loss.item()) * batch_items
        total_correct += float((predictions == targets).float().sum().item())
        total_items += batch_items

        for key in aux_totals:
            value = aux.get(key, torch.tensor(0.0, device=device))
            aux_totals[key] += float(value.detach().item()) * batch_items

    if total_items == 0:
        return {"loss": 0.0, "accuracy": 0.0, **aux_totals}

    return {
        "loss": total_loss / total_items,
        "accuracy": total_correct / total_items,
        "event_rate": aux_totals["event_rate"] / total_items,
        "active_fraction": aux_totals["active_fraction"] / total_items,
        "mask_sparsity": aux_totals["mask_sparsity"] / total_items,
    }


def write_summaries(output_dir: Path, rows: list[dict[str, object]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_completion_benchmark(args: argparse.Namespace) -> list[dict[str, object]]:
    config = CompletionTaskConfig(
        num_entities=args.num_entities,
        num_relations=args.num_relations,
        seq_len=args.seq_len,
        num_writes=args.num_writes,
        noise_std=args.noise_std,
    )
    input_size, context_size = feature_sizes(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.BCEWithLogitsLoss()
    summaries: list[dict[str, object]] = []

    for seed in args.seeds:
        set_seed(seed)
        train_x, train_context, train_y = generate_completion_split(
            args.train_samples,
            config=config,
            seed=(seed * 17) + 0,
            device="cpu",
        )
        val_x, val_context, val_y = generate_completion_split(
            args.val_samples,
            config=config,
            seed=(seed * 17) + 1,
            device="cpu",
        )
        test_x, test_context, test_y = generate_completion_split(
            args.test_samples,
            config=config,
            seed=(seed * 17) + 2,
            device="cpu",
        )

        train_loader = _make_loader(train_x, train_context, train_y, batch_size=args.batch_size, shuffle=True)
        val_loader = _make_loader(val_x, val_context, val_y, batch_size=args.batch_size, shuffle=False)
        test_loader = _make_loader(test_x, test_context, test_y, batch_size=args.batch_size, shuffle=False)

        for variant in args.variants:
            started = time.perf_counter()
            model = build_local_model(
                input_size=input_size,
                context_size=context_size,
                variant=variant,
                hidden_size=args.hidden_size,
                num_cells=args.num_cells,
                num_bands=args.num_bands,
            ).to(args.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            best_epoch = 1
            best_val_accuracy = float("-inf")
            best_val_loss = float("inf")
            best_state: dict[str, Tensor] | None = None

            for epoch in range(1, args.epochs + 1):
                model.train()
                for x_batch, context_batch, y_batch in train_loader:
                    x_batch = x_batch.to(args.device)
                    context_batch = context_batch.to(args.device)
                    y_batch = y_batch.to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    logits, _ = _unpack_model_output(model(x_batch, context_batch))
                    loss = criterion(logits, y_batch.reshape_as(logits))
                    loss.backward()
                    if args.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                    optimizer.step()

                val_metrics = evaluate_model(model, val_loader, device=args.device)
                if val_metrics["accuracy"] > best_val_accuracy:
                    best_epoch = epoch
                    best_val_accuracy = val_metrics["accuracy"]
                    best_val_loss = val_metrics["loss"]
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

            if best_state is not None:
                model.load_state_dict(best_state)

            test_metrics = evaluate_model(model, test_loader, device=args.device)
            summary = CompletionRunSummary(
                dataset="completion",
                variant=variant,
                seed=seed,
                params=count_params(model),
                best_epoch=best_epoch,
                val_loss=best_val_loss,
                val_accuracy=best_val_accuracy,
                test_loss=test_metrics["loss"],
                test_accuracy=test_metrics["accuracy"],
                event_rate=test_metrics["event_rate"],
                active_fraction=test_metrics["active_fraction"],
                mask_sparsity=test_metrics["mask_sparsity"],
                runtime_sec=time.perf_counter() - started,
            )
            row = asdict(summary)
            (output_dir / f"rhm_{variant.replace('-', '_')}_seed{seed}.json").write_text(
                json.dumps(row, indent=2),
                encoding="utf-8",
            )
            summaries.append(row)

    write_summaries(output_dir, summaries)
    return summaries


def run_locked_suite_smoke(args: argparse.Namespace) -> list[dict[str, object]]:
    workspace_root = Path(__file__).resolve().parents[1]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark
    from shared_benchmark.locked_context_phase_benchmark import DEFAULT_SPEC

    output_dir = Path(args.output_dir)
    summaries: list[dict[str, object]] = []

    for seed in args.seeds:
        for variant in args.variants:
            if variant == "synthesis":
                model = build_suite_model("locked_context_phase_window_v1", DEFAULT_SPEC.input_dim, DEFAULT_SPEC.context_dim)
            else:
                model = build_local_model(
                    input_size=DEFAULT_SPEC.input_dim,
                    context_size=DEFAULT_SPEC.context_dim,
                    variant=variant,
                    hidden_size=args.hidden_size,
                    num_cells=args.num_cells,
                    num_bands=args.num_bands,
                )

            variant_dir = output_dir / variant.replace("-", "_")
            summary = run_binary_benchmark(
                model,
                config=BenchmarkRunConfig(
                    benchmark_root=Path(args.shared_benchmark_dir),
                    output_dir=variant_dir,
                    seed=seed,
                    device=args.device,
                    epochs=args.epochs,
                    train_batch_size=args.batch_size,
                    eval_batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    grad_clip_norm=args.grad_clip_norm,
                    max_train_batches=args.max_train_batches,
                    max_eval_batches=args.max_eval_batches,
                ),
            )
            row = asdict(summary)
            row["variant"] = variant
            row["dataset"] = "locked_suite"
            (variant_dir / f"rhm_{variant.replace('-', '_')}_seed{seed}.json").write_text(
                json.dumps(row, indent=2),
                encoding="utf-8",
            )
            summaries.append(row)

    write_summaries(output_dir, summaries)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RHM benchmark runner.")
    parser.add_argument("--dataset", choices=("completion", "locked_suite"), default="completion")
    parser.add_argument("--variants", nargs="+", default=["synthesis"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--num-cells", type=int, default=16)
    parser.add_argument("--num-bands", type=int, default=3)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "smoke_out"))

    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--val-samples", type=int, default=128)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--num-entities", type=int, default=8)
    parser.add_argument("--num-relations", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--num-writes", type=int, default=4)
    parser.add_argument("--noise-std", type=float, default=0.02)

    parser.add_argument(
        "--shared-benchmark-dir",
        default=str(Path(__file__).resolve().parents[1] / "shared_benchmark"),
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    args = parser.parse_args()

    unsupported = [variant for variant in args.variants if variant not in VALID_VARIANTS]
    if unsupported:
        raise SystemExit(f"Unsupported variants: {unsupported}")
    return args


def main() -> None:
    args = parse_args()
    if args.dataset == "completion":
        run_completion_benchmark(args)
    else:
        run_locked_suite_smoke(args)


if __name__ == "__main__":
    main()
