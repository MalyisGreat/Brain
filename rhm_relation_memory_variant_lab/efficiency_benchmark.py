from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_data import CausalLMSpec as DataSpec
from fineweb_benchmark.causal_lm_data import build_causal_lm_suite
from fineweb_benchmark.causal_lm_models import get_causal_lm_specs
from fineweb_benchmark.run_rhm_scaling_study import TransformerByteLM
from rhm_relation_memory_variant_lab.run_variant_sweep import (
    BaselineRHMByteLM,
    VariantRHMByteLM,
    _masked_next_token_loss,
)


CORPUS_FILES = {
    "fineweb_edu": "raw/finewebedu_sample-10BT_750k.jsonl",
    "tinystories": "raw/tinystories_750k.jsonl",
    "wikitext": "raw/wikitext103_raw_750k.jsonl",
    "ultrachat": "raw/ultrachat_200k_750k.jsonl",
}


class LMBatchDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(self, payload: dict[str, Tensor]) -> None:
        self.input_ids = payload["input_ids"]
        self.target_ids = payload["target_ids"]
        self.loss_mask = payload["loss_mask"]
        self.context = payload["context"]

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            self.input_ids[index],
            self.target_ids[index],
            self.loss_mask[index],
            self.context[index],
        )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scalarize(value: Any) -> float | None:
    if isinstance(value, Tensor) and value.numel() == 1:
        return float(value.detach().cpu().item())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _load_suite(
    *,
    root: Path,
    corpus: str,
    train_bytes: int,
    seq_len: int,
    eval_bytes: int,
) -> tuple[dict[str, Any], DataLoader, DataLoader]:
    raw_relative = CORPUS_FILES[corpus]
    cache_dir = root / "efficiency_causal_lm_data" / f"{Path(raw_relative).stem}_{train_bytes}"
    manifest = build_causal_lm_suite(
        root,
        output_dir=cache_dir,
        spec=DataSpec(
            seq_len=seq_len,
            train_stride=seq_len,
            eval_stride=seq_len,
            context_dim=4,
            max_train_bytes=train_bytes,
            max_eval_bytes=eval_bytes,
            raw_sample_relative_path=raw_relative,
        ),
    )
    train_payload = torch.load(cache_dir / "train.pt", map_location="cpu")
    val_payload = torch.load(cache_dir / "val.pt", map_location="cpu")
    train_loader = DataLoader(LMBatchDataset(train_payload), batch_size=16, shuffle=True)
    val_loader = DataLoader(LMBatchDataset(val_payload), batch_size=16, shuffle=False)
    return manifest, train_loader, val_loader


def _cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _build_model(
    *,
    model_name: str,
    vocab_size: int,
    seq_len: int,
    embed_dim: int,
    width_scale: float,
    current_best_variant: str,
) -> tuple[nn.Module, dict[str, Any]]:
    if model_name == "current_best":
        return (
            VariantRHMByteLM(
                vocab_size=vocab_size,
                max_seq_len=seq_len,
                embed_dim=embed_dim,
                context_dim=4,
                variant_name=current_best_variant,
            ),
            {"model_family": "variant_rhm", "variant_name": current_best_variant},
        )
    if model_name == "baseline_current":
        return (
            BaselineRHMByteLM(
                vocab_size=vocab_size,
                max_seq_len=seq_len,
                embed_dim=embed_dim,
                context_dim=4,
            ),
            {"model_family": "baseline_rhm"},
        )
    if model_name == "transformer":
        return (
            TransformerByteLM(
                vocab_size=vocab_size,
                max_seq_len=seq_len,
                embed_dim=embed_dim,
                context_dim=4,
                width_scale=width_scale,
            ),
            {"model_family": "transformer"},
        )
    specs = get_causal_lm_specs(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        embed_dim=embed_dim,
        context_dim=4,
        width_scale=width_scale,
        architectures=[model_name],
    )
    return specs[model_name].build_model(), {"model_family": model_name}


def _evaluate(model: nn.Module, loader: DataLoader, device: str, *, max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0.0
    aux_totals: dict[str, float] = {}
    with torch.no_grad():
        for batch_index, (input_ids, target_ids, loss_mask, context) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            output = model(input_ids.to(device), context.to(device))
            loss, weight = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
            preds = output["logits"].argmax(dim=-1)
            correct = ((preds == target_ids.to(device)) * (loss_mask.to(device) > 0.0)).float().sum()
            w = float(weight.item())
            total_loss += float(loss.item()) * w
            total_weight += w
            total_correct += float(correct.item())
            for key in ("event_rate", "active_fraction", "coherence", "router_sparsity"):
                scalar = _scalarize(output.get(key))
                if scalar is not None:
                    aux_totals[key] = aux_totals.get(key, 0.0) + (scalar * w)
    return {
        "loss": total_loss / max(total_weight, 1.0),
        "token_accuracy": total_correct / max(total_weight, 1.0),
        "tokens": total_weight,
        **{key: value / max(total_weight, 1.0) for key, value in aux_totals.items()},
    }


def _efficiency_score(*, loss_drop: float, runtime_sec: float, train_tokens: int, params: int) -> dict[str, float]:
    runtime = max(runtime_sec, 1e-6)
    tokens = max(float(train_tokens), 1.0)
    param_millions = max(params / 1_000_000.0, 1e-6)
    return {
        "loss_drop_per_sec": loss_drop / runtime,
        "loss_drop_per_million_tokens": loss_drop / (tokens / 1_000_000.0),
        "loss_drop_per_param_second_proxy": loss_drop / (runtime * param_millions),
    }


def run_probe(
    *,
    root: Path,
    corpus: str,
    train_bytes: int,
    model_name: str,
    device: str,
    seq_len: int,
    embed_dim: int,
    width_scale: float,
    max_updates: int,
    eval_interval: int,
    eval_bytes: int,
    current_best_variant: str,
) -> dict[str, Any]:
    _set_seed(0)
    manifest, train_loader, val_loader = _load_suite(
        root=root,
        corpus=corpus,
        train_bytes=train_bytes,
        seq_len=seq_len,
        eval_bytes=eval_bytes,
    )
    model, model_meta = _build_model(
        model_name=model_name,
        vocab_size=int(manifest["vocab_size"]),
        seq_len=seq_len,
        embed_dim=embed_dim,
        width_scale=width_scale,
        current_best_variant=current_best_variant,
    )
    model = model.to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = _cycle(train_loader)
    curve: list[dict[str, Any]] = []
    train_tokens_seen = 0
    started = time.perf_counter()

    initial_eval = _evaluate(model, val_loader, device, max_batches=8)
    curve.append({"step": 0, "train_tokens_seen": 0, **initial_eval})

    for step in range(1, max_updates + 1):
        model.train()
        input_ids, target_ids, loss_mask, context = next(train_iter)
        output = model(input_ids.to(device), context.to(device))
        loss, weight = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_tokens_seen += int(weight.item())
        if step % eval_interval == 0 or step == max_updates:
            evaluation = _evaluate(model, val_loader, device, max_batches=8)
            curve.append({"step": step, "train_tokens_seen": train_tokens_seen, **evaluation})

    runtime_sec = time.perf_counter() - started
    best_row = min(curve[1:], key=lambda row: row["loss"])
    loss_drop = float(initial_eval["loss"]) - float(best_row["loss"])
    efficiency = _efficiency_score(
        loss_drop=loss_drop,
        runtime_sec=runtime_sec,
        train_tokens=train_tokens_seen,
        params=params,
    )
    row = {
        "corpus": corpus,
        "train_bytes": train_bytes,
        "model": model_name,
        "params": params,
        "initial_val_loss": float(initial_eval["loss"]),
        "best_val_loss": float(best_row["loss"]),
        "final_token_accuracy": float(curve[-1]["token_accuracy"]),
        "loss_drop": loss_drop,
        "train_tokens_seen": train_tokens_seen,
        "runtime_sec": runtime_sec,
        "tokens_per_sec": train_tokens_seen / max(runtime_sec, 1e-6),
        "mean_event_rate": float(curve[-1].get("event_rate", 0.0)),
        "mean_active_fraction": float(curve[-1].get("active_fraction", 0.0)),
        "mean_coherence": float(curve[-1].get("coherence", 0.0)),
        "mean_router_sparsity": float(curve[-1].get("router_sparsity", 0.0)),
        **efficiency,
        **model_meta,
        "curve": curve,
    }
    return row


def _load_current_best_variant(lab_root: Path) -> str:
    current_best = json.loads((lab_root / "current_best.json").read_text(encoding="utf-8"))
    return str(current_best["best_variant_name"])


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    best_loss = sorted(rows, key=lambda row: row["best_val_loss"])
    best_efficiency = sorted(rows, key=lambda row: row["loss_drop_per_sec"], reverse=True)
    best_sample = sorted(rows, key=lambda row: row["loss_drop_per_million_tokens"], reverse=True)
    lines = [
        "# Efficiency Benchmark Report",
        "",
        "This benchmark emphasizes early-learning efficiency rather than only final loss.",
        "",
        "## Best By Validation Loss",
    ]
    for row in best_loss[:5]:
        lines.append(
            f"- `{row['model']}` on `{row['corpus']}` `{row['train_bytes']}` bytes: loss `{row['best_val_loss']:.4f}`, runtime `{row['runtime_sec']:.2f}s`, params `{row['params']}`"
        )
    lines.extend(["", "## Best By Loss Drop Per Second"])
    for row in best_efficiency[:5]:
        lines.append(
            f"- `{row['model']}` on `{row['corpus']}` `{row['train_bytes']}` bytes: `{row['loss_drop_per_sec']:.6f}` loss/sec"
        )
    lines.extend(["", "## Best By Loss Drop Per Million Tokens Seen"])
    for row in best_sample[:5]:
        lines.append(
            f"- `{row['model']}` on `{row['corpus']}` `{row['train_bytes']}` bytes: `{row['loss_drop_per_million_tokens']:.4f}` loss / 1M train tokens"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Efficiency-first benchmark for RHM moonshot variants.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument(
        "--lab-root",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "efficiency_benchmark_runs",
    )
    parser.add_argument("--corpora", nargs="+", default=["fineweb_edu", "tinystories"])
    parser.add_argument("--train-bytes", nargs="+", type=int, default=[150000, 750000])
    parser.add_argument("--models", nargs="+", default=["gru", "transformer", "rhm", "current_best"])
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--width-scale", type=float, default=1.0)
    parser.add_argument("--max-updates", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--eval-bytes", type=int, default=65536)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    current_best_variant = _load_current_best_variant(args.lab_root)

    rows: list[dict[str, Any]] = []
    for corpus in args.corpora:
        for train_bytes in args.train_bytes:
            for model_name in args.models:
                print(f"running {model_name} | corpus={corpus} | train_bytes={train_bytes}", flush=True)
                rows.append(
                    run_probe(
                        root=args.root,
                        corpus=corpus,
                        train_bytes=train_bytes,
                        model_name=model_name,
                        device=args.device,
                        seq_len=args.seq_len,
                        embed_dim=args.embed_dim,
                        width_scale=args.width_scale,
                        max_updates=args.max_updates,
                        eval_interval=args.eval_interval,
                        eval_bytes=args.eval_bytes,
                        current_best_variant=current_best_variant,
                    )
                )

    summary = {
        "suite_name": "rhm_efficiency_benchmark_v1",
        "current_best_variant": current_best_variant,
        "rows": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_rows = []
    for row in rows:
        flat = {key: value for key, value in row.items() if key != "curve"}
        csv_rows.append(flat)
    _write_csv(args.output_dir / "summary.csv", csv_rows)
    _write_report(args.output_dir / "report.md", rows)


if __name__ == "__main__":
    main()
