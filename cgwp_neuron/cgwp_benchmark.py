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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cgwp_model import CGWPNeuron, generate_cgwp_data, set_seed
from shared_benchmark.locked_context_phase_benchmark import load_split


@dataclass
class RunSummary:
    model: str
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
    coincidence_rate: float
    active_fraction: float
    coherence: float
    mask_sparsity: float
    effective_weight_sparsity: float
    runtime_sec: float


def count_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def evaluate(model: CGWPNeuron, loader: DataLoader, device: str) -> dict[str, float]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_examples = 0
    total_loss = 0.0
    total_correct = 0.0
    total_event = 0.0
    total_coincidence = 0.0
    total_active = 0.0
    total_coherence = 0.0
    total_mask = 0.0
    total_effective = 0.0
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
            total_examples += batch
            total_loss += loss.item() * batch
            total_correct += (preds == yb).float().sum().item()
            total_event += float(out["event_rate"].item()) * batch
            total_coincidence += float(out["coincidence_rate"].item()) * batch
            total_active += float(out["active_fraction"].item()) * batch
            total_coherence += float(out.get("coherence", torch.tensor(1.0, device=xb.device)).item()) * batch
            total_mask += float(out["mask_sparsity"].item()) * batch
            total_effective += float(out["effective_weight_sparsity"].item()) * batch
    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "event_rate": total_event / total_examples,
        "coincidence_rate": total_coincidence / total_examples,
        "active_fraction": total_active / total_examples,
        "coherence": total_coherence / total_examples,
        "mask_sparsity": total_mask / total_examples,
        "effective_weight_sparsity": total_effective / total_examples,
    }


def _apply_limit(
    split: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    limit: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if limit is None:
        return split
    if limit <= 0:
        raise ValueError("Limits must be positive integers.")
    x, context, y = split
    return x[:limit], context[:limit], y[:limit]


def load_dataset(
    dataset: str,
    device: str,
    seq_len: int,
    train_size: int,
    val_size: int,
    test_size: int,
    shared_benchmark_dir: Path,
    train_limit: int | None,
    val_limit: int | None,
    test_limit: int | None,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if dataset == "toy":
        return (
            _apply_limit(generate_cgwp_data(train_size, seq_len=seq_len, device=device), train_limit),
            _apply_limit(generate_cgwp_data(val_size, seq_len=seq_len, device=device), val_limit),
            _apply_limit(generate_cgwp_data(test_size, seq_len=seq_len, device=device), test_limit),
        )
    if dataset == "locked_shared":
        train = load_split(shared_benchmark_dir, "train", device=device)
        val = load_split(shared_benchmark_dir, "val", device=device)
        test = load_split(shared_benchmark_dir, "test", device=device)
        return (
            _apply_limit((train["x"], train["context"], train["y"]), train_limit),
            _apply_limit((val["x"], val["context"], val["y"]), val_limit),
            _apply_limit((test["x"], test["context"], test["y"]), test_limit),
        )
    raise ValueError(f"Unsupported dataset={dataset}.")


def train_once(
    seed: int,
    output_dir: Path,
    device: str,
    dataset: str = "toy",
    variant: str = "base",
    shared_benchmark_dir: Path | None = None,
    train_size: int = 128,
    val_size: int = 64,
    test_size: int = 64,
    seq_len: int = 64,
    batch_size: int = 32,
    epochs: int = 2,
    lr: float = 3e-3,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
) -> RunSummary:
    set_seed(seed)
    benchmark_dir = shared_benchmark_dir or (ROOT / "shared_benchmark")
    (x_train, c_train, y_train), (x_val, c_val, y_val), (x_test, c_test, y_test) = load_dataset(
        dataset=dataset,
        device=device,
        seq_len=seq_len,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        shared_benchmark_dir=benchmark_dir,
        train_limit=train_limit,
        val_limit=val_limit,
        test_limit=test_limit,
    )

    train_loader = DataLoader(TensorDataset(x_train, c_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, c_val, y_val), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(x_test, c_test, y_test), batch_size=batch_size)

    delay_steps: tuple[int, ...]
    phase_modulation = False
    if variant == "base":
        delay_steps = ()
    elif variant == "delay_coincidence":
        delay_steps = (1, 2, 4, 8)
    elif variant == "phase_locked_delay":
        delay_steps = (1, 2, 4, 8)
        phase_modulation = True
    else:
        raise ValueError(f"Unsupported variant={variant}.")

    model = CGWPNeuron(
        input_dim=x_train.shape[-1],
        context_dim=c_train.shape[-1],
        delay_steps=delay_steps,
        phase_modulation=phase_modulation,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_metrics: dict[str, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, cb, yb in train_loader:
            xb = xb.to(device)
            cb = cb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb, cb)
            loss = criterion(out["logits"], yb) + 0.001 * out["active_fraction"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device)
        if best_metrics is None or val_metrics["accuracy"] > best_metrics["accuracy"]:
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    assert best_state is not None
    assert best_metrics is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    summary = RunSummary(
        model="cgwp",
        dataset=dataset,
        variant=variant,
        seed=seed,
        params=count_params(model),
        best_epoch=best_epoch,
        val_loss=best_metrics["loss"],
        val_accuracy=best_metrics["accuracy"],
        test_loss=test_metrics["loss"],
        test_accuracy=test_metrics["accuracy"],
        event_rate=test_metrics["event_rate"],
        coincidence_rate=test_metrics["coincidence_rate"],
        active_fraction=test_metrics["active_fraction"],
        coherence=test_metrics["coherence"],
        mask_sparsity=test_metrics["mask_sparsity"],
        effective_weight_sparsity=test_metrics["effective_weight_sparsity"],
        runtime_sec=time.perf_counter() - start,
    )
    (output_dir / f"cgwp_seed{seed}.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def aggregate_runs(runs: list[RunSummary]) -> dict[str, Any]:
    keys = [
        "val_accuracy",
        "test_accuracy",
        "val_loss",
        "test_loss",
        "event_rate",
        "coincidence_rate",
        "active_fraction",
        "coherence",
        "mask_sparsity",
        "effective_weight_sparsity",
        "runtime_sec",
    ]
    out: dict[str, Any] = {
        "model": "cgwp",
        "dataset": runs[0].dataset,
        "variant": runs[0].variant,
        "params": runs[0].params,
        "seeds": [run.seed for run in runs],
        "runs": [asdict(run) for run in runs],
    }
    for key in keys:
        values = torch.tensor([float(getattr(run, key)) for run in runs], dtype=torch.float32)
        out[f"mean_{key}"] = float(values.mean().item())
        out[f"std_{key}"] = float(values.std(unbiased=False).item())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["cgwp"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--dataset", choices=["toy", "locked_shared"], default="locked_shared")
    parser.add_argument("--variant", choices=["base", "delay_coincidence", "phase_locked_delay"], default="base")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output-dir", default="smoke_out")
    parser.add_argument("--shared-benchmark-dir", default=str(ROOT / "shared_benchmark"))
    args = parser.parse_args()

    if args.models != ["cgwp"]:
        raise ValueError("This compact sandbox only supports --models cgwp.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        runs.append(
            train_once(
                seed=seed,
                output_dir=output_dir,
                device=args.device,
                dataset=args.dataset,
                variant=args.variant,
                shared_benchmark_dir=Path(args.shared_benchmark_dir),
                train_size=args.train_size,
                val_size=args.val_size,
                test_size=args.test_size,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                train_limit=args.train_limit,
                val_limit=args.val_limit,
                test_limit=args.test_limit,
            )
        )
    summary = [aggregate_runs(runs)]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
