from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from locked_adapter import load_shared_benchmark
from prdbn_model import PRDBNClassifier, RunSummary, generate_prdbn_sequences, set_seed


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def prdbn_rate_penalty(rate: Tensor, *, target: float = 0.20, scale: float = 0.01) -> Tensor:
    return scale * torch.square(rate - target)


def build_loader(payload: Dict[str, Tensor], size: int, batch_size: int, shuffle: bool) -> DataLoader:
    cap = min(size, payload["x"].shape[0])
    dataset = TensorDataset(
        payload["x"][:cap],
        payload["context"][:cap],
        payload["y"][:cap],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    total_event = 0.0
    total_active = 0.0
    with torch.no_grad():
        for xb, ctx, yb in loader:
            xb = xb.to(device)
            ctx = ctx.to(device)
            yb = yb.to(device)
            out = model(xb, context=ctx)
            preds = (torch.sigmoid(out["logits"]) >= 0.5).float()
            batch = xb.shape[0]
            total += batch
            correct += (preds == yb).float().sum().item()
            total_event += float(out["event_rate"].item()) * batch
            total_active += float(out["active_fraction"].item()) * batch
    return {
        "accuracy": correct / total,
        "event_rate": total_event / total,
        "active_fraction": total_active / total,
    }


def make_synthetic_payloads(
    seed: int,
    train_size: int,
    val_size: int,
    test_size: int,
    seq_len: int,
    device: str,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor], Dict[str, Tensor]]:
    sizes = [train_size, val_size, test_size]
    payloads: list[Dict[str, Tensor]] = []
    for split_offset, size in enumerate(sizes):
        set_seed(seed * 97 + split_offset)
        x, context, y = generate_prdbn_sequences(
            size,
            seq_len=seq_len,
            device=device,
            return_context=True,
        )
        payloads.append({"x": x, "context": context, "y": y})
    return payloads[0], payloads[1], payloads[2]


def resolve_locked_manifest(args: argparse.Namespace) -> Path:
    if args.manifest_path:
        return Path(args.manifest_path)
    if args.shared_benchmark_dir:
        return Path(args.shared_benchmark_dir) / "manifest.json"
    raise SystemExit("locked_shared requires --shared-benchmark-dir or --manifest-path")


def load_payloads(
    args: argparse.Namespace,
    seed: int,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor], Dict[str, Tensor], str]:
    if args.dataset == "synthetic":
        train_payload, val_payload, test_payload = make_synthetic_payloads(
            seed=seed,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            seq_len=args.seq_len,
            device=args.device,
        )
        return train_payload, val_payload, test_payload, "synthetic_prdbn_v1"

    manifest_path = resolve_locked_manifest(args)
    manifest, splits = load_shared_benchmark(manifest_path=manifest_path, device=args.device)
    train_payload = splits["train"]
    val_payload = splits["val"]
    test_payload = splits["test"]
    benchmark_name = manifest.get("benchmark_name")
    if benchmark_name is None:
        benchmark_name = manifest.get("spec", {}).get("name", "locked_shared")
    return train_payload, val_payload, test_payload, str(benchmark_name)


def train_once(
    seed: int,
    train_size: int,
    val_size: int,
    test_size: int,
    seq_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    output_dir: Path,
    train_payload: Dict[str, Tensor],
    val_payload: Dict[str, Tensor],
    test_payload: Dict[str, Tensor],
    dataset: str,
    benchmark_name: str,
) -> RunSummary:
    set_seed(seed)
    context_dim = int(train_payload["context"].shape[-1])
    model = PRDBNClassifier(context_dim=context_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = build_loader(train_payload, train_size, batch_size, shuffle=True)
    val_loader = build_loader(val_payload, val_size, batch_size, shuffle=False)
    test_loader = build_loader(test_payload, test_size, batch_size, shuffle=False)

    best_val = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, ctx, yb in train_loader:
            xb = xb.to(device)
            ctx = ctx.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb, context=ctx)
            loss = loss_fn(out["logits"], yb) + prdbn_rate_penalty(out["event_rate"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)

    summary = RunSummary(
        model="prdbn",
        dataset=dataset,
        seed=seed,
        params=count_params(model),
        best_epoch=best_epoch,
        val_accuracy=val_metrics["accuracy"],
        test_accuracy=test_metrics["accuracy"],
        event_rate=test_metrics["event_rate"],
        active_fraction=test_metrics["active_fraction"],
        benchmark_name=benchmark_name,
    )
    (output_dir / f"prdbn_seed{seed}.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    return summary


def aggregate(runs: list[RunSummary]) -> dict[str, object]:
    def mean(values: list[float]) -> float:
        return float(sum(values) / len(values))

    return {
        "model": "prdbn",
        "dataset": runs[0].dataset,
        "seeds": [run.seed for run in runs],
        "params": runs[0].params,
        "runs": [run.to_dict() for run in runs],
        "mean_val_accuracy": mean([run.val_accuracy for run in runs]),
        "mean_test_accuracy": mean([run.test_accuracy for run in runs]),
        "mean_event_rate": mean([run.event_rate for run in runs]),
        "mean_active_fraction": mean([run.active_fraction for run in runs]),
        "benchmark_name": runs[0].benchmark_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prdbn"])
    parser.add_argument("--dataset", choices=["synthetic", "locked_shared"], default="synthetic")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=128)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output-dir", default="prdbn_results")
    parser.add_argument("--shared-benchmark-dir")
    parser.add_argument("--manifest-path")
    parser.add_argument("--shared-train-limit", type=int)
    parser.add_argument("--shared-val-limit", type=int)
    parser.add_argument("--shared-test-limit", type=int)
    args = parser.parse_args()

    if args.models != ["prdbn"] and args.models != ["prdbn",]:
        raise SystemExit("This sandbox currently supports only --models prdbn")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        train_payload, val_payload, test_payload, benchmark_name = load_payloads(args, seed)
        train_size = args.train_size
        val_size = args.val_size
        test_size = args.test_size
        if args.dataset == "locked_shared":
            train_size = args.shared_train_limit or int(train_payload["x"].shape[0])
            val_size = args.shared_val_limit or int(val_payload["x"].shape[0])
            test_size = args.shared_test_limit or int(test_payload["x"].shape[0])
        runs.append(
            train_once(
                seed=seed,
                train_size=train_size,
                val_size=val_size,
                test_size=test_size,
                seq_len=args.seq_len,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                output_dir=output_dir,
                train_payload=train_payload,
                val_payload=val_payload,
                test_payload=test_payload,
                dataset=args.dataset,
                benchmark_name=benchmark_name,
            )
        )

    summary = [aggregate(runs)]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
