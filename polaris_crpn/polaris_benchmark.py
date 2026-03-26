from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polaris_crpn_model import PolarisCrpnSequenceModel
from polaris_tasks import build_task_splits, task_names


@dataclass
class RunSummary:
    task: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    event_rate: float
    active_fraction: float
    phase_alignment: float
    router_sparsity: float
    runtime_sec: float


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def make_loader(split: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(*split), batch_size=batch_size, shuffle=shuffle)


def evaluate(model: PolarisCrpnSequenceModel, loader: DataLoader, device: str) -> dict[str, float]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total = 0
    loss_total = 0.0
    correct_total = 0.0
    event_total = 0.0
    active_total = 0.0
    phase_total = 0.0
    router_total = 0.0
    with torch.no_grad():
        for xb, cb, yb in loader:
            xb = xb.to(device)
            cb = cb.to(device)
            yb = yb.to(device)
            out = model(xb, cb)
            logits = out["logits"]
            loss = criterion(logits, yb)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            batch = xb.shape[0]
            total += batch
            loss_total += float(loss.item()) * batch
            correct_total += float((preds == yb).float().sum().item())
            event_total += float(out["event_rate"].item()) * batch
            active_total += float(out["active_fraction"].item()) * batch
            phase_total += float(out["phase_alignment"].item()) * batch
            router_total += float(out["router_sparsity"].item()) * batch
    return {
        "loss": loss_total / total,
        "accuracy": correct_total / total,
        "event_rate": event_total / total,
        "active_fraction": active_total / total,
        "phase_alignment": phase_total / total,
        "router_sparsity": router_total / total,
    }


def train_one(
    *,
    task_name: str,
    seed: int,
    output_dir: Path,
    hidden_size: int,
    num_lobes: int,
    branches_per_lobe: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    train_size: int | None,
    val_size: int | None,
    test_size: int | None,
) -> RunSummary:
    set_seed(seed)
    spec, train_split, val_split, test_split = build_task_splits(
        task_name,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        base_seed=seed * 101,
    )
    model = PolarisCrpnSequenceModel(
        input_size=spec.input_size,
        context_size=spec.context_size,
        hidden_size=hidden_size,
        num_lobes=num_lobes,
        branches_per_lobe=branches_per_lobe,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = make_loader(train_split, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_split, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(test_split, batch_size=batch_size, shuffle=False)

    best_val = float("-inf")
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, cb, yb in train_loader:
            xb = xb.to(device)
            cb = cb.to(device)
            yb = yb.to(device)
            out = model(xb, cb)
            logits = out["logits"]
            loss = criterion(logits, yb)
            loss = loss + (0.0025 * out["event_rate"]) + (0.0015 * out["router_sparsity"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)
    runtime_sec = time.perf_counter() - started
    summary = RunSummary(
        task=task_name,
        seed=seed,
        params=count_params(model),
        best_epoch=best_epoch,
        val_loss=val_metrics["loss"],
        val_accuracy=val_metrics["accuracy"],
        test_loss=test_metrics["loss"],
        test_accuracy=test_metrics["accuracy"],
        event_rate=test_metrics["event_rate"],
        active_fraction=test_metrics["active_fraction"],
        phase_alignment=test_metrics["phase_alignment"],
        router_sparsity=test_metrics["router_sparsity"],
        runtime_sec=runtime_sec,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{task_name}_seed{seed}.json"
    result_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def run_suite(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    tasks = task_names() if args.task == "suite" else [args.task]
    rows: list[dict[str, Any]] = []
    for task_name in tasks:
        task_dir = output_dir / task_name
        for seed in args.seeds:
            summary = train_one(
                task_name=task_name,
                seed=seed,
                output_dir=task_dir,
                hidden_size=args.hidden_size,
                num_lobes=args.num_lobes,
                branches_per_lobe=args.branches_per_lobe,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                train_size=args.train_size,
                val_size=args.val_size,
                test_size=args.test_size,
            )
            rows.append(asdict(summary))

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.task == "suite":
        aggregate: dict[str, Any] = {"tasks": {}, "mean_test_accuracy": 0.0}
        means: list[float] = []
        for task_name in tasks:
            task_rows = [row for row in rows if row["task"] == task_name]
            task_mean = sum(float(row["test_accuracy"]) for row in task_rows) / len(task_rows)
            means.append(task_mean)
            aggregate["tasks"][task_name] = {
                "mean_test_accuracy": task_mean,
                "runs": len(task_rows),
            }
        aggregate["mean_test_accuracy"] = sum(means) / len(means)
        (output_dir / "suite_summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=task_names() + ["suite"], default="suite")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--num-lobes", type=int, default=3)
    parser.add_argument("--branches-per-lobe", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=str(ROOT / "suite_out"))
    return parser.parse_args()


def main() -> None:
    run_suite(parse_args())


if __name__ == "__main__":
    main()
