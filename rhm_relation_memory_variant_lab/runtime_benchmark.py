from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_models import GRUByteLM
from rhm_relation_memory.rhm_model import set_seed
from rhm_relation_memory_variant_lab.run_variant_sweep import (
    VariantRHMByteLM,
    _load_lm_loaders,
    _masked_next_token_loss,
)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _build_model(model_name: str, *, vocab_size: int, device: str) -> nn.Module:
    if model_name == "gru":
        return GRUByteLM(vocab_size=vocab_size, max_seq_len=96, embed_dim=64, context_dim=4).to(device)
    return VariantRHMByteLM(
        vocab_size=vocab_size,
        max_seq_len=96,
        embed_dim=64,
        context_dim=4,
        variant_name=model_name,
    ).to(device)


def _evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, device: str) -> dict[str, float]:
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


def _run_model(
    *,
    root: Path,
    model_name: str,
    device: str,
    max_updates: int,
    eval_interval: int,
    index: int,
    total_models: int,
) -> dict[str, Any]:
    set_seed(0)
    manifest, train_loader, val_loader = _load_lm_loaders(root, "raw/finewebedu_sample-10BT_750k.jsonl")
    model = _build_model(model_name, vocab_size=int(manifest["vocab_size"]), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = iter(train_loader)
    curve: list[dict[str, float]] = []
    train_start = time.perf_counter()
    print(
        f"[{index}/{total_models}] starting {model_name} | planned_updates={max_updates} | eval_every={eval_interval}",
        flush=True,
    )

    initial = _evaluate(model, val_loader, device)
    curve.append({"step": 0, **initial})
    step_durations: list[float] = []
    tokens_per_step = int(train_loader.batch_size) * 96

    for step in range(1, max_updates + 1):
        model.train()
        try:
            input_ids, target_ids, loss_mask, context = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, target_ids, loss_mask, context = next(train_iter)
        del context
        step_start = time.perf_counter()
        output = model(input_ids.to(device), None)
        loss, _ = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step_durations.append(time.perf_counter() - step_start)

        if step % eval_interval == 0 or step == max_updates:
            evaluation = _evaluate(model, val_loader, device)
            curve.append({"step": step, **evaluation})
            elapsed = time.perf_counter() - train_start
            avg_step = elapsed / max(step, 1)
            eta = avg_step * (max_updates - step)
            width = 20
            filled = int(round(width * step / max_updates))
            bar = f"[{'#' * filled}{'-' * (width - filled)}]"
            print(
                f"{bar} {step}/{max_updates} {model_name} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)} | val_loss={evaluation['loss']:.4f}",
                flush=True,
            )

    total_runtime = time.perf_counter() - train_start
    best_row = min(curve[1:], key=lambda row: row["loss"])
    params = sum(p.numel() for p in model.parameters())
    mean_step = sum(step_durations) / max(len(step_durations), 1)
    return {
        "model": model_name,
        "params": int(params),
        "runtime_sec": total_runtime,
        "mean_step_sec": mean_step,
        "tokens_per_sec": float(tokens_per_step / max(mean_step, 1.0e-6)),
        "curve": curve,
        "best_val_loss": float(best_row["loss"]),
        "final_token_accuracy": float(curve[-1]["token_accuracy"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dedicated runtime benchmark for the stride-3 lazy-entity RHM variants.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "runtime_results",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-updates", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "gru",
            "surprise_role_gate_microcells_stride3",
            "surprise_role_gate_microcells_stride3_lazyentities",
        ],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(
        f"Planned models: {len(args.models)} | Expected runtime on {args.device} is roughly {_format_duration(len(args.models) * max(args.max_updates, 1) * 8)} to {_format_duration(len(args.models) * max(args.max_updates, 1) * 14)}.",
        flush=True,
    )

    results = {"models": []}
    for index, model_name in enumerate(args.models, start=1):
        results["models"].append(
            _run_model(
                root=args.root,
                model_name=model_name,
                device=args.device,
                max_updates=args.max_updates,
                eval_interval=args.eval_interval,
                index=index,
                total_models=len(args.models),
            )
        )
        (args.output_dir / "progress.json").write_text(
            json.dumps(
                {
                    "completed": index,
                    "total": len(args.models),
                    "last_model": model_name,
                    "elapsed_sec": time.perf_counter() - started,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    results["models"].sort(key=lambda row: row["best_val_loss"])
    results["elapsed_sec"] = time.perf_counter() - started
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
