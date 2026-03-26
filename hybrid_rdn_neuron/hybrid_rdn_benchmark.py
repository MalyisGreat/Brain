from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from hybrid_rdn_model import (
    GRUSequenceModel,
    HybridRDNSequenceModel,
    generate_multi_sine_data,
    generate_phase_language_data,
    set_seed,
)


@dataclass
class RunSummary:
    task: str
    model: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    test_loss: float
    test_accuracy: float | None
    test_mae: float | None
    event_rate: float
    active_fraction: float
    router_sparsity: float | None
    coherence: float | None
    runtime_sec: float


DEFAULT_SHARED_ROOT = Path("e:/DEVNEW/workspace/20260323_resonant_moonshot/shared_benchmark")


def count_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def build_model(
    task: str,
    model_name: str,
    vocab_size: int = 14,
    locked_input_size: int = 4,
    locked_context_dim: int = 3,
    branch_periods: list[float] | None = None,
    apical_selective_gate: bool = False,
) -> nn.Module:
    if task == "multi_sine":
        if model_name == "gru":
            return GRUSequenceModel(input_size=1, hidden_size=24, output_size=1)
        if model_name == "resonator":
            return HybridRDNSequenceModel(input_size=1, hidden_size=16, output_size=1, branches=3, phase_gate=False, goldilocks=False)
        if model_name == "hybrid_rdn":
            return HybridRDNSequenceModel(input_size=1, hidden_size=16, output_size=1, branches=3, phase_gate=True, goldilocks=True)
    if task == "phase_language":
        if model_name == "gru":
            return GRUSequenceModel(input_size=vocab_size, hidden_size=28, output_size=vocab_size, embedding_size=12)
        if model_name == "resonator":
            return HybridRDNSequenceModel(input_size=vocab_size, hidden_size=20, output_size=vocab_size, branches=3, embedding_size=12, phase_gate=False, goldilocks=False)
        if model_name == "hybrid_rdn":
            return HybridRDNSequenceModel(input_size=vocab_size, hidden_size=20, output_size=vocab_size, branches=3, embedding_size=12, phase_gate=True, goldilocks=True)
    if task == "locked_shared":
        if model_name == "gru":
            return GRUSequenceModel(input_size=locked_input_size + locked_context_dim, hidden_size=24, output_size=1)
        if model_name == "resonator":
            return HybridRDNSequenceModel(
                input_size=locked_input_size,
                hidden_size=20,
                output_size=1,
                branches=4,
                phase_gate=False,
                goldilocks=False,
                apical_size=locked_context_dim,
                branch_periods=branch_periods,
            )
        if model_name == "hybrid_rdn":
            return HybridRDNSequenceModel(
                input_size=locked_input_size,
                hidden_size=20,
                output_size=1,
                branches=4,
                phase_gate=True,
                goldilocks=True,
                apical_size=locked_context_dim,
                apical_selective_gate=apical_selective_gate,
                branch_periods=branch_periods,
            )
    raise ValueError(f"Unsupported task/model: {task} / {model_name}")


def _load_locked_shared_split(
    shared_root: Path,
    split_name: str,
    device: str = "cpu",
    limit: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    payload = torch.load(shared_root / "splits" / f"{split_name}.pt", map_location=device)
    x = payload["x"]
    context = payload["context"]
    y = payload["y"]
    if limit is not None:
        x = x[:limit]
        context = context[:limit]
        y = y[:limit]
    return (
        x.to(device),
        context.to(device),
        y.to(device),
    )


def _prepare_locked_shared_batch(xb: Tensor, context: Tensor, preprocess: str) -> tuple[Tensor, Tensor]:
    apical = context.unsqueeze(1).expand(-1, xb.shape[1], -1)
    if preprocess == "raw":
        return xb, apical
    if preprocess != "routed":
        raise ValueError(f"Unsupported locked-shared preprocess: {preprocess}")

    pulses = xb[..., :2]
    target_mask = context[:, None, :2]
    target_signal = (pulses * target_mask).sum(dim=-1, keepdim=True)
    distractor_signal = (pulses * (1.0 - target_mask)).sum(dim=-1, keepdim=True)
    selected_phase = (1.0 - 2.0 * context[:, None, 2:3]) * xb[..., 3:4]
    x_routed = torch.cat([target_signal, distractor_signal, xb[..., 2:4], selected_phase], dim=-1)
    return x_routed, apical


def _forward_locked_shared(
    model_name: str,
    model: nn.Module,
    xb: Tensor,
    context: Tensor,
    preprocess: str,
) -> dict[str, Tensor]:
    model_x, apical = _prepare_locked_shared_batch(xb, context, preprocess=preprocess)
    if model_name == "gru":
        return model(torch.cat([model_x, apical], dim=-1))
    return model(model_x, apical=apical)


def _pool_sequence_logits(predictions: Tensor, pool: str) -> Tensor:
    logits = predictions.squeeze(-1)
    if pool == "last":
        return logits[:, -1]
    if pool == "mean":
        return logits.mean(dim=1)
    if pool == "max":
        return logits.max(dim=1).values
    if pool == "logsumexp":
        return torch.logsumexp(logits, dim=1) - math.log(logits.shape[1])
    raise ValueError(f"Unsupported sequence pool: {pool}")


def evaluate(
    task: str,
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    device: str,
    shared_preprocess: str = "raw",
    shared_pool: str = "last",
) -> dict[str, float | None]:
    model.eval()
    total_examples = 0
    total_loss = 0.0
    total_correct = 0.0
    total_mae = 0.0
    total_event = 0.0
    total_active = 0.0
    total_router_sparsity = 0.0
    total_coherence = 0.0
    router_examples = 0
    coherence_examples = 0

    with torch.no_grad():
        for batch in loader:
            if task == "locked_shared":
                xb, context_b, yb = batch
                xb = xb.to(device)
                context_b = context_b.to(device)
                yb = yb.to(device)
                out = _forward_locked_shared(model_name, model, xb, context_b, preprocess=shared_preprocess)
            else:
                xb, yb = batch
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
            preds = out["predictions"]
            batch_size = xb.shape[0]
            total_examples += batch_size
            total_event += float(out["event_rate"].item()) * batch_size
            total_active += float(out["active_fraction"].item()) * batch_size
            router_sparsity = out.get("router_sparsity")
            if router_sparsity is not None:
                total_router_sparsity += float(router_sparsity.item()) * batch_size
                router_examples += batch_size
            coherence = out.get("coherence")
            if coherence is not None:
                total_coherence += float(coherence.item()) * batch_size
                coherence_examples += batch_size

            if task == "multi_sine":
                total_loss += torch.nn.functional.mse_loss(preds, yb, reduction="mean").item() * batch_size
                total_mae += torch.nn.functional.l1_loss(preds, yb, reduction="mean").item() * batch_size
            elif task == "locked_shared":
                logits = _pool_sequence_logits(preds, pool=shared_pool)
                total_loss += torch.nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="mean").item() * batch_size
                total_correct += ((logits > 0.0) == (yb > 0.5)).float().mean().item() * batch_size
            else:
                logits = preds.reshape(-1, preds.shape[-1])
                targets = yb.reshape(-1)
                total_loss += torch.nn.functional.cross_entropy(logits, targets, reduction="mean").item() * batch_size
                total_correct += (logits.argmax(dim=-1) == targets).float().mean().item() * batch_size

    result: dict[str, float | None] = {
        "loss": total_loss / total_examples,
        "event_rate": total_event / total_examples,
        "active_fraction": total_active / total_examples,
        "router_sparsity": None if router_examples == 0 else total_router_sparsity / router_examples,
        "coherence": None if coherence_examples == 0 else total_coherence / coherence_examples,
        "accuracy": None,
        "mae": None,
    }
    if task == "multi_sine":
        result["mae"] = total_mae / total_examples
    else:
        result["accuracy"] = total_correct / total_examples
    return result


def train_once(
    task: str,
    model_name: str,
    seed: int,
    output_dir: Path,
    device: str,
    train_size: int,
    val_size: int,
    test_size: int,
    seq_len: int,
    batch_size: int,
    epochs: int,
    lr: float,
    shared_root: Path,
    shared_preprocess: str,
    branch_periods: list[float] | None,
    apical_selective_gate: bool,
    shared_pool: str,
    shared_train_limit: int | None,
    shared_val_limit: int | None,
    shared_test_limit: int | None,
) -> RunSummary:
    set_seed(seed)
    locked_input_size = 4
    locked_context_dim = 3
    if task == "multi_sine":
        x_train, y_train = generate_multi_sine_data(train_size, seq_len=seq_len, device="cpu")
        x_val, y_val = generate_multi_sine_data(val_size, seq_len=seq_len, device="cpu")
        x_test, y_test = generate_multi_sine_data(test_size, seq_len=seq_len, device="cpu")
        vocab_size = 0
        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size)
        test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)
    else:
        if task == "phase_language":
            x_train, y_train = generate_phase_language_data(train_size, seq_len=seq_len, device="cpu")
            x_val, y_val = generate_phase_language_data(val_size, seq_len=seq_len, device="cpu")
            x_test, y_test = generate_phase_language_data(test_size, seq_len=seq_len, device="cpu")
            vocab_size = 14
            train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size)
            test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)
        elif task == "locked_shared":
            x_train, context_train, y_train = _load_locked_shared_split(shared_root, "train", device="cpu", limit=shared_train_limit)
            x_val, context_val, y_val = _load_locked_shared_split(shared_root, "val", device="cpu", limit=shared_val_limit)
            x_test, context_test, y_test = _load_locked_shared_split(shared_root, "test", device="cpu", limit=shared_test_limit)
            vocab_size = 0
            locked_input_size = 4 if shared_preprocess == "raw" else 5
            train_loader = DataLoader(TensorDataset(x_train, context_train, y_train), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(x_val, context_val, y_val), batch_size=batch_size)
            test_loader = DataLoader(TensorDataset(x_test, context_test, y_test), batch_size=batch_size)
        else:
            raise ValueError(f"Unsupported task: {task}")

    model = build_model(
        task,
        model_name,
        vocab_size=vocab_size,
        locked_input_size=locked_input_size,
        locked_context_dim=locked_context_dim,
        branch_periods=branch_periods,
        apical_selective_gate=apical_selective_gate,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_metrics: dict[str, float | None] | None = None
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    best_score = float("inf")
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if task == "locked_shared":
                xb, context_b, yb = batch
                xb = xb.to(device)
                context_b = context_b.to(device)
                yb = yb.to(device)
                out = _forward_locked_shared(model_name, model, xb, context_b, preprocess=shared_preprocess)
                logits = _pool_sequence_logits(out["predictions"], pool=shared_pool)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb)
            else:
                xb, yb = batch
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                preds = out["predictions"]
                if task == "multi_sine":
                    loss = torch.nn.functional.mse_loss(preds, yb)
                else:
                    loss = torch.nn.functional.cross_entropy(preds.reshape(-1, preds.shape[-1]), yb.reshape(-1))
            if model_name == "hybrid_rdn":
                loss = loss + 0.001 * out["event_rate"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate(task, model_name, model, val_loader, device, shared_preprocess=shared_preprocess, shared_pool=shared_pool)
        score = float(val_metrics["loss"])
        if score < best_score:
            best_score = score
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    assert best_state is not None
    assert best_metrics is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate(task, model_name, model, test_loader, device, shared_preprocess=shared_preprocess, shared_pool=shared_pool)
    summary = RunSummary(
        task=task,
        model=model_name,
        seed=seed,
        params=count_params(model),
        best_epoch=best_epoch,
        val_loss=float(best_metrics["loss"]),
        test_loss=float(test_metrics["loss"]),
        test_accuracy=None if test_metrics["accuracy"] is None else float(test_metrics["accuracy"]),
        test_mae=None if test_metrics["mae"] is None else float(test_metrics["mae"]),
        event_rate=float(test_metrics["event_rate"]),
        active_fraction=float(test_metrics["active_fraction"]),
        router_sparsity=None if test_metrics["router_sparsity"] is None else float(test_metrics["router_sparsity"]),
        coherence=None if test_metrics["coherence"] is None else float(test_metrics["coherence"]),
        runtime_sec=time.perf_counter() - start,
    )
    (output_dir / f"{model_name}_seed{seed}.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def aggregate_runs(task: str, model_name: str, runs: list[RunSummary]) -> dict[str, Any]:
    keys = ["val_loss", "test_loss", "event_rate", "active_fraction", "runtime_sec"]
    if task == "multi_sine":
        keys.append("test_mae")
    else:
        keys.append("test_accuracy")
    optional_keys = ["router_sparsity", "coherence"]

    out: dict[str, Any] = {
        "task": task,
        "model": model_name,
        "params": runs[0].params,
        "seeds": [run.seed for run in runs],
        "runs": [asdict(run) for run in runs],
    }
    for key in keys:
        values = [getattr(run, key) for run in runs if getattr(run, key) is not None]
        tensor = torch.tensor(values, dtype=torch.float32)
        out[f"mean_{key}"] = float(tensor.mean().item())
        out[f"std_{key}"] = float(tensor.std(unbiased=False).item())
    for key in optional_keys:
        values = [getattr(run, key) for run in runs if getattr(run, key) is not None]
        if not values:
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        out[f"mean_{key}"] = float(tensor.mean().item())
        out[f"std_{key}"] = float(tensor.std(unbiased=False).item())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["multi_sine", "phase_language", "locked_shared"], default="phase_language")
    parser.add_argument("--models", nargs="+", default=["gru", "resonator", "hybrid_rdn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output-dir", default="smoke_out")
    parser.add_argument("--shared-root", default=str(DEFAULT_SHARED_ROOT))
    parser.add_argument("--shared-preprocess", choices=["raw", "routed"], default="raw")
    parser.add_argument("--shared-pool", choices=["last", "mean", "max", "logsumexp"], default="last")
    parser.add_argument("--branch-periods", nargs="+", type=float, default=None)
    parser.add_argument("--apical-selective-gate", action="store_true")
    parser.add_argument("--shared-train-limit", type=int, default=None)
    parser.add_argument("--shared-val-limit", type=int, default=None)
    parser.add_argument("--shared-test-limit", type=int, default=None)
    args = parser.parse_args()

    allowed = {"gru", "resonator", "hybrid_rdn"}
    for model_name in args.models:
        if model_name not in allowed:
            raise ValueError(f"Unsupported model: {model_name}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for model_name in args.models:
        runs = []
        for seed in args.seeds:
            runs.append(
                train_once(
                    task=args.task,
                    model_name=model_name,
                    seed=seed,
                    output_dir=output_dir,
                    device=args.device,
                    train_size=args.train_size,
                    val_size=args.val_size,
                    test_size=args.test_size,
                    seq_len=args.seq_len,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    lr=args.lr,
                    shared_root=Path(args.shared_root),
                    shared_preprocess=args.shared_preprocess,
                    branch_periods=args.branch_periods,
                    apical_selective_gate=args.apical_selective_gate,
                    shared_pool=args.shared_pool,
                    shared_train_limit=args.shared_train_limit,
                    shared_val_limit=args.shared_val_limit,
                    shared_test_limit=args.shared_test_limit,
                )
            )
        summaries.append(aggregate_runs(args.task, model_name, runs))

    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
