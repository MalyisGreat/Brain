from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rhm_relation_memory.rhm_model import (  # noqa: E402
    generate_async_binding_data,
    generate_role_completion_data,
    set_seed,
)
from rhm_relation_memory_variant_lab.run_variant_sweep import (  # noqa: E402
    VariantRHMByteLM,
    _load_lm_loaders,
    _masked_next_token_loss,
    _native_model,
)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _evaluate_lm(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0.0
    with torch.no_grad():
        for input_ids, target_ids, loss_mask, context in loader:
            del context
            output = model(input_ids.to(device), None)
            loss, weight = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
            preds = output["logits"].argmax(dim=-1)
            correct = ((preds == target_ids.to(device)) * (loss_mask.to(device) > 0.0)).float().sum()
            w = float(weight.item())
            total_loss += float(loss.item()) * w
            total_weight += w
            total_correct += float(correct.item())
    return {
        "loss": total_loss / max(total_weight, 1.0),
        "token_accuracy": total_correct / max(total_weight, 1.0),
    }


def _run_lm_seed(
    *,
    root: Path,
    model_name: str,
    raw_sample_relative_path: str,
    device: str,
    seed: int,
    max_updates: int,
    eval_interval: int,
) -> dict[str, Any]:
    set_seed(seed)
    manifest, train_loader, val_loader = _load_lm_loaders(root, raw_sample_relative_path)
    model = VariantRHMByteLM(
        vocab_size=int(manifest["vocab_size"]),
        max_seq_len=96,
        embed_dim=64,
        context_dim=4,
        variant_name=model_name,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = iter(train_loader)
    curve: list[dict[str, float]] = []
    start = time.perf_counter()

    curve.append({"step": 0, **_evaluate_lm(model, val_loader, device)})
    for step in range(1, max_updates + 1):
        model.train()
        try:
            input_ids, target_ids, loss_mask, context = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, target_ids, loss_mask, context = next(train_iter)
        del context
        output = model(input_ids.to(device), None)
        loss, _ = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % eval_interval == 0 or step == max_updates:
            curve.append({"step": step, **_evaluate_lm(model, val_loader, device)})
    best = min(curve[1:], key=lambda row: row["loss"])
    return {
        "seed": seed,
        "best_val_loss": float(best["loss"]),
        "final_token_accuracy": float(curve[-1]["token_accuracy"]),
        "runtime_sec": time.perf_counter() - start,
        "curve": curve,
    }


def _native_batch(task: str, split: str, device: str) -> tuple[Tensor, Tensor, Tensor]:
    n_samples = 256 if split == "train" else 96
    if task == "async_bind":
        return generate_async_binding_data(n_samples, seq_len=48, input_size=12, context_size=4, device=device)
    if task == "role_completion":
        return generate_role_completion_data(n_samples, seq_len=20, input_size=18, context_size=18, device=device)
    raise ValueError(f"unknown task: {task}")


def _maybe_shuffle_labels(y: Tensor, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(y.shape[0], generator=gen)
    return y[perm.to(y.device)]


def _run_native_seed(
    *,
    model_name: str,
    task: str,
    device: str,
    seed: int,
    epochs: int,
    shuffled_labels: bool,
) -> dict[str, Any]:
    set_seed(seed)
    model = _native_model(model_name, task, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_x, train_context, train_y = _native_batch(task, "train", device)
    val_x, val_context, val_y = _native_batch(task, "val", device)
    if shuffled_labels:
        train_y = _maybe_shuffle_labels(train_y, seed + 1000)
        val_y = _maybe_shuffle_labels(val_y, seed + 2000)
    train_loader = DataLoader(TensorDataset(train_x, train_context, train_y), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_context, val_y), batch_size=32, shuffle=False)

    def evaluate() -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        total_count = 0.0
        total_correct = 0.0
        with torch.no_grad():
            for xb, cb, yb in val_loader:
                output = model(xb, cb)
                logits = output["logits"]
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                count = float(yb.numel())
                total_loss += float(loss.item()) * count
                total_count += count
                total_correct += float((preds == yb).float().sum().item())
        return {"loss": total_loss / total_count, "accuracy": total_correct / total_count}

    curve = [{"epoch": 0, **evaluate()}]
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, cb, yb in train_loader:
            output = model(xb, cb)
            loss = F.binary_cross_entropy_with_logits(output["logits"], yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        curve.append({"epoch": epoch, **evaluate()})
    best = min(curve[1:], key=lambda row: row["loss"])
    return {
        "seed": seed,
        "best_val_loss": float(best["loss"]),
        "final_accuracy": float(curve[-1]["accuracy"]),
        "curve": curve,
        "shuffled_labels": shuffled_labels,
    }


def _summarize_runs(runs: list[dict[str, Any]], loss_key: str, acc_key: str) -> dict[str, float]:
    losses = [float(row[loss_key]) for row in runs]
    accs = [float(row[acc_key]) for row in runs]
    runtimes = [float(row.get("runtime_sec", 0.0)) for row in runs if "runtime_sec" in row]
    return {
        "mean_loss": sum(losses) / len(losses),
        "min_loss": min(losses),
        "max_loss": max(losses),
        "mean_accuracy": sum(accs) / len(accs),
        "std_accuracy": float(torch.tensor(accs).std(unbiased=False).item()) if len(accs) > 1 else 0.0,
        "mean_runtime_sec": (sum(runtimes) / len(runtimes)) if runtimes else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness audit for RHM variant benchmarks.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "robustness_audit",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lm-updates", type=int, default=6)
    parser.add_argument("--native-epochs", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "moonshot_skipsemantic_compresscache",
            "moonshot_compresscache_preservebridge",
            "moonshot_compresscache_sparsecombo_reconstruct",
        ],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    domains = [
        ("fineweb", "raw/finewebedu_sample-10BT_750k.jsonl"),
        ("tinystories", "raw/tinystories_750k.jsonl"),
    ]
    total_steps = len(args.models) * (len(domains) * len(args.seeds) + 4 * len(args.seeds))
    started = time.perf_counter()
    completed = 0
    results: dict[str, Any] = {"models": []}

    print(
        f"Planned robustness audit: {len(args.models)} models, {total_steps} stages, expected runtime roughly {_format_duration(total_steps * 8)} to {_format_duration(total_steps * 14)}.",
        flush=True,
    )

    for model_name in args.models:
        row: dict[str, Any] = {"model": model_name, "lm": {}, "native": {}}
        for domain_name, raw_path in domains:
            domain_runs = []
            for seed in args.seeds:
                elapsed = time.perf_counter() - started
                avg = elapsed / completed if completed else 45.0
                eta = avg * (total_steps - completed)
                print(
                    f"[{completed:02d}/{total_steps:02d}] {model_name}:lm:{domain_name}:seed{seed} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
                    flush=True,
                )
                domain_runs.append(
                    _run_lm_seed(
                        root=args.root,
                        model_name=model_name,
                        raw_sample_relative_path=raw_path,
                        device=args.device,
                        seed=seed,
                        max_updates=args.lm_updates,
                        eval_interval=max(1, args.lm_updates // 2),
                    )
                )
                completed += 1
            row["lm"][domain_name] = {
                "runs": domain_runs,
                "summary": _summarize_runs(domain_runs, "best_val_loss", "final_token_accuracy"),
            }

        for task in ("async_bind", "role_completion"):
            clean_runs = []
            shuffled_runs = []
            for seed in args.seeds:
                elapsed = time.perf_counter() - started
                avg = elapsed / completed if completed else 45.0
                eta = avg * (total_steps - completed)
                print(
                    f"[{completed:02d}/{total_steps:02d}] {model_name}:{task}:clean:seed{seed} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
                    flush=True,
                )
                clean_runs.append(
                    _run_native_seed(
                        model_name=model_name,
                        task=task,
                        device=args.device,
                        seed=seed,
                        epochs=args.native_epochs,
                        shuffled_labels=False,
                    )
                )
                completed += 1

                elapsed = time.perf_counter() - started
                avg = elapsed / completed if completed else 45.0
                eta = avg * (total_steps - completed)
                print(
                    f"[{completed:02d}/{total_steps:02d}] {model_name}:{task}:shuffled:seed{seed} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
                    flush=True,
                )
                shuffled_runs.append(
                    _run_native_seed(
                        model_name=model_name,
                        task=task,
                        device=args.device,
                        seed=seed,
                        epochs=args.native_epochs,
                        shuffled_labels=True,
                    )
                )
                completed += 1

            row["native"][task] = {
                "clean_runs": clean_runs,
                "clean_summary": _summarize_runs(clean_runs, "best_val_loss", "final_accuracy"),
                "shuffled_runs": shuffled_runs,
                "shuffled_summary": _summarize_runs(shuffled_runs, "best_val_loss", "final_accuracy"),
                "accuracy_gap_vs_shuffled": (
                    _summarize_runs(clean_runs, "best_val_loss", "final_accuracy")["mean_accuracy"]
                    - _summarize_runs(shuffled_runs, "best_val_loss", "final_accuracy")["mean_accuracy"]
                ),
            }

        row["robustness_flags"] = {
            "tinystories_generalizes": row["lm"]["tinystories"]["summary"]["mean_loss"]
            <= row["lm"]["fineweb"]["summary"]["mean_loss"] + 0.15,
            "async_bind_not_reward_hacked": abs(row["native"]["async_bind"]["shuffled_summary"]["mean_accuracy"] - 0.5) < 0.10,
            "role_completion_not_reward_hacked": abs(row["native"]["role_completion"]["shuffled_summary"]["mean_accuracy"] - 0.5) < 0.10,
        }
        results["models"].append(row)
        (args.output_dir / "progress.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "total": total_steps,
                    "last_model": model_name,
                    "elapsed_sec": time.perf_counter() - started,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    results["elapsed_sec"] = time.perf_counter() - started
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
