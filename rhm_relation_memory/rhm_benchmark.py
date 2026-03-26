from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from rhm_relation_memory.rhm_model import (
        GRUBinaryBaseline,
        ResonantHypergraphMemoryModel,
        generate_async_binding_data,
        generate_role_completion_data,
        set_seed,
    )
except ImportError:
    from rhm_model import (  # type: ignore
        GRUBinaryBaseline,
        ResonantHypergraphMemoryModel,
        generate_async_binding_data,
        generate_role_completion_data,
        set_seed,
    )
from shared_benchmark import BenchmarkRunConfig, default_forward, run_binary_benchmark


@dataclass(frozen=True)
class NativeTaskSpec:
    name: str
    input_size: int
    context_size: int
    train_size: int
    val_size: int
    test_size: int
    seq_len: int
    generator: Callable[..., tuple[Tensor, Tensor, Tensor]]


NATIVE_TASKS: dict[str, NativeTaskSpec] = {
    "async_bind": NativeTaskSpec(
        name="async_bind",
        input_size=12,
        context_size=4,
        train_size=512,
        val_size=128,
        test_size=128,
        seq_len=48,
        generator=generate_async_binding_data,
    ),
    "role_completion": NativeTaskSpec(
        name="role_completion",
        input_size=18,
        context_size=18,
        train_size=512,
        val_size=128,
        test_size=128,
        seq_len=20,
        generator=generate_role_completion_data,
    ),
}


@dataclass
class NativeRunSummary:
    task: str
    model: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    runtime_sec: float
    aux_metrics: dict[str, float]


def _build_model(name: str, input_size: int, context_size: int, hidden_size: int) -> nn.Module:
    if name == "gru":
        return GRUBinaryBaseline(input_size=input_size, context_size=context_size, hidden_size=hidden_size)
    if name == "rhm":
        return ResonantHypergraphMemoryModel(
            input_size=input_size,
            context_size=context_size,
            hidden_size=hidden_size,
            num_entities=max(8, hidden_size // 4),
            num_relation_cells=max(12, hidden_size // 3),
        )
    raise KeyError(f"Unsupported model {name}")


def _build_native_loaders(spec: NativeTaskSpec, seed: int) -> dict[str, DataLoader]:
    def make_split(count: int, split_seed: int) -> TensorDataset:
        set_seed(split_seed)
        x, context, y = spec.generator(
            count,
            seq_len=spec.seq_len,
            input_size=spec.input_size,
            context_size=spec.context_size,
            device="cpu",
        )
        return TensorDataset(x.cpu(), context.cpu(), y.cpu())

    return {
        "train": DataLoader(make_split(spec.train_size, 1000 + seed), batch_size=32, shuffle=True),
        "val": DataLoader(make_split(spec.val_size, 2000 + seed), batch_size=64, shuffle=False),
        "test": DataLoader(make_split(spec.test_size, 3000 + seed), batch_size=64, shuffle=False),
    }


def _evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, Any]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    aux_totals: dict[str, float] = {
        "event_rate": 0.0,
        "active_fraction": 0.0,
        "coherence": 0.0,
        "router_sparsity": 0.0,
    }
    aux_batches = 0
    with torch.no_grad():
        for x, context, y in loader:
            x = x.to(device)
            context = context.to(device)
            y = y.to(device)
            output = model(x, context)
            logits = output["logits"] if isinstance(output, dict) else output
            logits = logits.reshape(-1)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * int(y.numel())
            preds = (torch.sigmoid(logits) >= 0.5).float()
            total_correct += int((preds == y).sum().item())
            total_count += int(y.numel())
            if isinstance(output, dict):
                for key in aux_totals:
                    value = output.get(key)
                    if isinstance(value, Tensor) and value.numel() == 1:
                        aux_totals[key] += float(value.item())
                aux_batches += 1
    metrics = {
        "loss": total_loss / max(total_count, 1),
        "accuracy": total_correct / max(total_count, 1),
    }
    if aux_batches > 0:
        metrics["aux"] = {key: value / aux_batches for key, value in aux_totals.items()}
    return metrics


def run_native_task(
    *,
    task: str,
    model_name: str,
    seed: int,
    device: str,
    epochs: int,
    hidden_size: int,
    lr: float,
) -> NativeRunSummary:
    spec = NATIVE_TASKS[task]
    set_seed(seed)
    loaders = _build_native_loaders(spec, seed=seed)
    model = _build_model(model_name, spec.input_size, spec.context_size, hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_epoch = 0
    best_val = float("-inf")
    best_state: dict[str, Tensor] | None = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, context, y in loaders["train"]:
            x = x.to(device)
            context = context.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x, context)
            logits = output["logits"] if isinstance(output, dict) else output
            logits = logits.reshape(-1)
            loss = criterion(logits, y)
            if isinstance(output, dict):
                loss = loss + 0.001 * output.get("event_rate", torch.tensor(0.0, device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_metrics = _evaluate(model, loaders["val"], device=device)
        if val_metrics["accuracy"] >= best_val:
            best_val = float(val_metrics["accuracy"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = _evaluate(model, loaders["val"], device=device)
    test_metrics = _evaluate(model, loaders["test"], device=device)
    runtime_sec = time.perf_counter() - started

    return NativeRunSummary(
        task=task,
        model=model_name,
        seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        best_epoch=best_epoch,
        val_loss=float(val_metrics["loss"]),
        val_accuracy=float(val_metrics["accuracy"]),
        test_loss=float(test_metrics["loss"]),
        test_accuracy=float(test_metrics["accuracy"]),
        runtime_sec=float(runtime_sec),
        aux_metrics=test_metrics.get("aux", {}),
    )


class RHMLockedSharedAdapter(nn.Module):
    def __init__(self, *, input_size: int = 4, context_size: int = 3, hidden_size: int = 48) -> None:
        super().__init__()
        self.core = ResonantHypergraphMemoryModel(
            input_size=input_size,
            context_size=context_size,
            hidden_size=hidden_size,
            num_entities=10,
            num_relation_cells=14,
        )

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        return self.core(x, context)


class GRULockedSharedAdapter(nn.Module):
    def __init__(self, *, input_size: int = 4, context_size: int = 3, hidden_size: int = 32) -> None:
        super().__init__()
        self.core = GRUBinaryBaseline(input_size=input_size, context_size=context_size, hidden_size=hidden_size)

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        return self.core(x, context)


def run_locked_shared(
    *,
    model_name: str,
    seed: int,
    device: str,
    epochs: int,
    hidden_size: int,
    shared_root: Path,
    output_dir: Path,
    max_train_batches: int | None,
    max_eval_batches: int | None,
) -> dict[str, Any]:
    if model_name == "rhm":
        model = RHMLockedSharedAdapter(hidden_size=hidden_size)
    elif model_name == "gru":
        model = GRULockedSharedAdapter(hidden_size=max(24, hidden_size // 2))
    else:
        raise KeyError(f"Unsupported locked_shared model {model_name}")

    summary = run_binary_benchmark(
        model,
        config=BenchmarkRunConfig(
            benchmark_root=shared_root,
            output_dir=output_dir,
            seed=seed,
            device=device,
            epochs=epochs,
            train_batch_size=32,
            eval_batch_size=64,
            max_train_batches=max_train_batches,
            max_eval_batches=max_eval_batches,
        ),
        forward_fn=default_forward,
    )
    return asdict(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["async_bind", "role_completion", "locked_shared"], default="async_bind")
    parser.add_argument("--models", nargs="+", default=["gru", "rhm"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shared-root", default=r"e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        default=r"e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\results",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for model_name in args.models:
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            if args.task == "locked_shared":
                payload = run_locked_shared(
                    model_name=model_name,
                    seed=seed,
                    device=args.device,
                    epochs=args.epochs,
                    hidden_size=args.hidden_size,
                    shared_root=Path(args.shared_root),
                    output_dir=model_dir,
                    max_train_batches=args.max_train_batches,
                    max_eval_batches=args.max_eval_batches,
                )
            else:
                payload = asdict(
                    run_native_task(
                        task=args.task,
                        model_name=model_name,
                        seed=seed,
                        device=args.device,
                        epochs=args.epochs,
                        hidden_size=args.hidden_size,
                        lr=args.lr,
                    )
                )
            row_path = model_dir / f"{model_name}_seed{seed}.json"
            row_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            rows.append(payload | {"model": model_name, "seed": seed})

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
