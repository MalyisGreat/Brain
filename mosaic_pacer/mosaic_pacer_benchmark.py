from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .mosaic_pacer_model import MosaicPacerSequenceModel
    from .mosaic_pacer_tasks import (
        generate_multimodal_bind_data,
        generate_phase_match_data,
        generate_role_completion_data,
        set_seed,
    )
except ImportError:
    from mosaic_pacer_model import MosaicPacerSequenceModel
    from mosaic_pacer_tasks import (
        generate_multimodal_bind_data,
        generate_phase_match_data,
        generate_role_completion_data,
        set_seed,
    )


TASK_GENERATORS: dict[str, Callable[..., tuple[Tensor, Tensor, Tensor]]] = {
    "phase_match": generate_phase_match_data,
    "multimodal_bind": generate_multimodal_bind_data,
    "role_completion": generate_role_completion_data,
}


@dataclass
class RunSummary:
    task: str
    model: str
    seed: int
    params: int
    val_accuracy: float
    test_accuracy: float
    test_loss: float
    runtime_sec: float
    event_rate: float | None = None
    active_fraction: float | None = None


class GRUBaseline(nn.Module):
    def __init__(self, input_size: int, context_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.context_proj = nn.Linear(context_size, input_size)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        ctx = self.context_proj(context).unsqueeze(1)
        sequence, _ = self.gru(x + ctx)
        return {"logits": self.head(sequence[:, -1]).squeeze(-1)}


def _build_dataloaders(task: str, *, train_size: int, val_size: int, test_size: int, batch_size: int, input_size: int, context_size: int) -> dict[str, DataLoader]:
    generator = TASK_GENERATORS[task]
    train = generator(train_size, input_size=input_size, context_size=context_size)
    val = generator(val_size, input_size=input_size, context_size=context_size)
    test = generator(test_size, input_size=input_size, context_size=context_size)
    return {
        "train": DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True),
        "val": DataLoader(TensorDataset(*val), batch_size=batch_size, shuffle=False),
        "test": DataLoader(TensorDataset(*test), batch_size=batch_size, shuffle=False),
    }


def _evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0
    event_total = 0.0
    active_total = 0.0
    with torch.no_grad():
        for x, context, y in loader:
            x = x.to(device)
            context = context.to(device)
            y = y.to(device)
            output = model(x, context)
            logits = output["logits"] if isinstance(output, dict) else output
            loss = criterion(logits, y)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            batch_size = int(y.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_correct += float((preds == y).float().sum().item())
            total_examples += batch_size
            if isinstance(output, dict):
                event_total += float(output.get("event_rate", 0.0)) * batch_size
                active_total += float(output.get("active_fraction", 0.0)) * batch_size
    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "event_rate": event_total / total_examples,
        "active_fraction": active_total / total_examples,
    }


def run_single(
    *,
    task: str,
    model_name: str,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    output_dir: Path,
    input_size: int = 8,
    context_size: int = 4,
    train_size: int = 128,
    val_size: int = 64,
    test_size: int = 64,
    device: str = "cpu",
) -> RunSummary:
    set_seed(seed)
    loaders = _build_dataloaders(
        task,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        batch_size=batch_size,
        input_size=input_size,
        context_size=context_size,
    )

    if model_name == "gru":
        model = GRUBaseline(input_size=input_size, context_size=context_size, hidden_size=hidden_size)
    elif model_name == "mosaic_pacer":
        model = MosaicPacerSequenceModel(input_size=input_size, context_size=context_size, hidden_size=hidden_size)
    else:
        raise KeyError(f"Unsupported model {model_name}")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.BCEWithLogitsLoss()
    started = time.perf_counter()

    best_val = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for x, context, y in loaders["train"]:
            x = x.to(device)
            context = context.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x, context)
            logits = output["logits"] if isinstance(output, dict) else output
            loss = criterion(logits, y)
            if isinstance(output, dict):
                loss = loss + 0.001 * torch.as_tensor(output.get("event_rate", 0.0), device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_metrics = _evaluate(model, loaders["val"], device)
        if val_metrics["accuracy"] >= best_val:
            best_val = val_metrics["accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = _evaluate(model, loaders["val"], device)
    test_metrics = _evaluate(model, loaders["test"], device)
    runtime = time.perf_counter() - started

    summary = RunSummary(
        task=task,
        model=model_name,
        seed=seed,
        params=sum(param.numel() for param in model.parameters()),
        val_accuracy=val_metrics["accuracy"],
        test_accuracy=test_metrics["accuracy"],
        test_loss=test_metrics["loss"],
        runtime_sec=runtime,
        event_rate=test_metrics.get("event_rate"),
        active_fraction=test_metrics.get("active_fraction"),
    )
    task_dir = output_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / f"{task}_seed{seed}.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="suite", choices=["suite", "phase_match", "multimodal_bind", "role_completion"])
    parser.add_argument("--models", nargs="+", default=["gru", "mosaic_pacer"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "runs"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = ["phase_match", "multimodal_bind", "role_completion"] if args.task == "suite" else [args.task]

    rows: list[dict[str, object]] = []
    for task in tasks:
        for model_name in args.models:
            for seed in args.seeds:
                summary = run_single(
                    task=task,
                    model_name=model_name,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    hidden_size=args.hidden_size,
                    train_size=args.train_size,
                    val_size=args.val_size,
                    test_size=args.test_size,
                    output_dir=output_dir,
                    device=args.device,
                )
                rows.append(asdict(summary))

    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.task == "suite":
        aggregate = {}
        for model_name in args.models:
            model_rows = [row for row in rows if row["model"] == model_name]
            aggregate[model_name] = {
                "mean_test_accuracy": sum(float(row["test_accuracy"]) for row in model_rows) / max(1, len(model_rows)),
                "mean_val_accuracy": sum(float(row["val_accuracy"]) for row in model_rows) / max(1, len(model_rows)),
            }
        (output_dir / "suite_summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
