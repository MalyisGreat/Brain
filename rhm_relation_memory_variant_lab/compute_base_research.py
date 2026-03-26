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
    run_native_probe,
)


IDEAS: list[dict[str, str]] = [
    {
        "id": "01",
        "variant": "research_sparse_assoclite_skiplight",
        "title": "Mild chunk skipping",
        "question": "Can a very light skip policy reduce useless chunk updates without changing learning behavior?",
    },
    {
        "id": "02",
        "variant": "research_sparse_assoclite_relsharp",
        "title": "Sharper relation read",
        "question": "Can a more selective relation gate reduce wasted read work while preserving quality?",
    },
    {
        "id": "03",
        "variant": "research_sparse_assoclite_chunkresid",
        "title": "Chunk residual summary",
        "question": "Can a stronger chunk summary let the model update memory less often and still keep loss stable?",
    },
    {
        "id": "04",
        "variant": "research_sparse_assoclite_assocfallback",
        "title": "Associative fallback",
        "question": "Can weak-relation tokens bypass explicit relation memory and ride a cheaper associative path?",
    },
    {
        "id": "05",
        "variant": "research_sparse_assoclite_condskip",
        "title": "Conditional relation skipping",
        "question": "Can stronger relation-on-demand gating improve loss while suppressing unnecessary relation activity?",
    },
    {
        "id": "06",
        "variant": "compute_fusedpair_assoclite",
        "title": "Fused input-delta projection",
        "question": "Can one shared projection replace the separate input and delta matmuls without hurting learning?",
    },
    {
        "id": "07",
        "variant": "compute_lowrankrole_assoclite",
        "title": "Low-rank role scoring",
        "question": "Can the role-address path be compressed enough to cut scoring overhead without changing behavior?",
    },
    {
        "id": "08",
        "variant": "compute_celllite_condskip",
        "title": "Cell-lite conditional compute",
        "question": "Can fewer relation cells plus stronger gating give a better compute base?",
    },
    {
        "id": "09",
        "variant": "compute_entitylite_chunkresid",
        "title": "Entity-lite chunk residual",
        "question": "Can a smaller entity world with chunk residual transport preserve performance more efficiently?",
    },
    {
        "id": "10",
        "variant": "compute_combo_fastbase",
        "title": "Fused fast-base synthesis",
        "question": "Can chunk residuals, conditional skipping, and a fused projection combine into a better compute base?",
    },
]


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


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_forward_speed(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: str,
    repeats: int = 20,
) -> float:
    input_ids, _, _, context = batch
    del context
    x = input_ids.to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(x, None)
        _sync(device)
        start = time.perf_counter()
        for _ in range(repeats):
            _ = model(x, None)
        _sync(device)
    elapsed = time.perf_counter() - start
    tokens = int(x.numel()) * repeats
    return float(tokens / max(elapsed, 1.0e-6))


def _run_probe(
    *,
    root: Path,
    model_name: str,
    device: str,
    max_updates: int,
    eval_interval: int,
    output_dir: Path,
) -> dict[str, Any]:
    set_seed(0)
    manifest, train_loader, val_loader = _load_lm_loaders(root, "raw/finewebedu_sample-10BT_750k.jsonl")
    model = _build_model(model_name, vocab_size=int(manifest["vocab_size"]), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = iter(train_loader)
    curve: list[dict[str, float]] = []
    forward_tokens_per_sec = _measure_forward_speed(model, next(iter(val_loader)), device=device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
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
        _sync(device)
        step_durations.append(time.perf_counter() - step_start)
        if step % eval_interval == 0 or step == max_updates:
            curve.append({"step": step, **_evaluate(model, val_loader, device)})
    total_runtime = time.perf_counter() - start
    peak_memory_mb = 0.0
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_memory_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    params = sum(p.numel() for p in model.parameters())
    best_row = min(curve[1:], key=lambda row: row["loss"])
    mean_step_sec = sum(step_durations) / max(len(step_durations), 1)
    result = {
        "model": model_name,
        "params": int(params),
        "runtime_sec": float(total_runtime),
        "mean_step_sec": float(mean_step_sec),
        "train_tokens_per_sec": float(tokens_per_step / max(mean_step_sec, 1.0e-6)),
        "forward_tokens_per_sec": float(forward_tokens_per_sec),
        "peak_memory_mb": peak_memory_mb,
        "curve": curve,
        "best_val_loss": float(best_row["loss"]),
        "final_token_accuracy": float(curve[-1]["token_accuracy"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _shortlist(stage1_rows: list[dict[str, Any]], champion_name: str) -> list[str]:
    champion = next(row for row in stage1_rows if row["model"] == champion_name)
    champion_loss = float(champion["best_val_loss"])
    champion_runtime = float(champion["runtime_sec"])
    shortlisted: list[str] = []
    for row in stage1_rows:
        if row["model"] in {champion_name, "gru"}:
            continue
        loss = float(row["best_val_loss"])
        runtime = float(row["runtime_sec"])
        improves_loss = loss < champion_loss
        improves_runtime = runtime < (0.95 * champion_runtime)
        acceptable_loss = loss <= (1.01 * champion_loss)
        if improves_loss or (improves_runtime and acceptable_loss):
            shortlisted.append(row["model"])
    return shortlisted


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage compute-base research runner for RHM variants.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "compute_base_round1",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stage1-updates", type=int, default=6)
    parser.add_argument("--stage2-updates", type=int, default=10)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions_path = args.output_dir / "questions_and_ideas.json"
    questions_path.write_text(json.dumps(IDEAS, indent=2), encoding="utf-8")

    champion_name = "research_sparse_assoclite"
    stage1_models = ["gru", champion_name] + [idea["variant"] for idea in IDEAS]
    stage1_rows: list[dict[str, Any]] = []
    for idea in IDEAS:
        idea_dir = args.output_dir / "stage1" / f"idea_{idea['id']}_{idea['variant']}"
        idea_dir.mkdir(parents=True, exist_ok=True)
        (idea_dir / "question.txt").write_text(f"{idea['title']}\n\n{idea['question']}\n", encoding="utf-8")

    for model_name in stage1_models:
        stage1_rows.append(
            _run_probe(
                root=args.root,
                model_name=model_name,
                device=args.device,
                max_updates=args.stage1_updates,
                eval_interval=max(1, args.stage1_updates // 2),
                output_dir=args.output_dir / "stage1" / model_name,
            )
        )
    stage1_rows.sort(key=lambda row: row["best_val_loss"])
    shortlist = _shortlist(stage1_rows, champion_name=champion_name)

    stage2_models = ["gru", champion_name, *shortlist]
    stage2_rows: list[dict[str, Any]] = []
    stage2_native: dict[str, Any] = {}
    for model_name in stage2_models:
        stage2_rows.append(
            _run_probe(
                root=args.root,
                model_name=model_name,
                device=args.device,
                max_updates=args.stage2_updates,
                eval_interval=max(1, args.stage2_updates // 2),
                output_dir=args.output_dir / "stage2" / model_name,
            )
        )
        if model_name != "gru":
            stage2_native[model_name] = {
                "async_bind": run_native_probe(model_name=model_name, task="async_bind", device=args.device, epochs=2),
                "role_completion": run_native_probe(model_name=model_name, task="role_completion", device=args.device, epochs=2),
            }
    stage2_rows.sort(key=lambda row: row["best_val_loss"])

    summary = {
        "champion_name": champion_name,
        "stage1": {
            "models": stage1_rows,
            "shortlist": shortlist,
        },
        "stage2": {
            "models": stage2_rows,
            "native": stage2_native,
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
