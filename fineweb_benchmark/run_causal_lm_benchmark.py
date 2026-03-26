from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_data import CausalLMSpec as DataSpec
from fineweb_benchmark.causal_lm_data import build_causal_lm_suite
from fineweb_benchmark.causal_lm_models import get_causal_lm_specs


@dataclass(frozen=True)
class LMBatch:
    input_ids: Tensor
    target_ids: Tensor
    loss_mask: Tensor
    context: Tensor

    def to(self, device: str | torch.device) -> "LMBatch":
        return LMBatch(
            input_ids=self.input_ids.to(device),
            target_ids=self.target_ids.to(device),
            loss_mask=self.loss_mask.to(device),
            context=self.context.to(device),
        )


class PackedTensorDataset(Dataset[LMBatch]):
    def __init__(self, payload: dict[str, Tensor]) -> None:
        self.input_ids = payload["input_ids"]
        self.target_ids = payload["target_ids"]
        self.loss_mask = payload["loss_mask"]
        self.context = payload["context"]

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, index: int) -> LMBatch:
        return LMBatch(
            input_ids=self.input_ids[index],
            target_ids=self.target_ids[index],
            loss_mask=self.loss_mask[index],
            context=self.context[index],
        )


def _collate(batch: list[LMBatch]) -> LMBatch:
    return LMBatch(
        input_ids=torch.stack([item.input_ids for item in batch], dim=0),
        target_ids=torch.stack([item.target_ids for item in batch], dim=0),
        loss_mask=torch.stack([item.loss_mask for item in batch], dim=0),
        context=torch.stack([item.context for item in batch], dim=0),
    )


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _masked_next_token_loss(logits: Tensor, targets: Tensor, loss_mask: Tensor) -> tuple[Tensor, Tensor]:
    vocab_size = int(logits.shape[-1])
    losses = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none")
    weights = loss_mask.reshape(-1)
    total_weight = weights.sum().clamp_min(1.0)
    return (losses * weights).sum() / total_weight, total_weight


def _scalarize(value: Any) -> float | None:
    if isinstance(value, Tensor) and value.numel() == 1:
        return float(value.detach().cpu().item())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def evaluate_model(model: nn.Module, loader: DataLoader, device: str, max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0.0
    total_correct = 0.0
    aux_totals: dict[str, float] = {}

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = batch.to(device)
            output = model(batch.input_ids, batch.context)
            logits = output["logits"]
            loss, weight = _masked_next_token_loss(logits, batch.target_ids, batch.loss_mask)
            predictions = logits.argmax(dim=-1)
            correct = ((predictions == batch.target_ids) * (batch.loss_mask > 0.0)).float().sum()

            valid_weight = float(weight.detach().cpu().item())
            total_nll += float(loss.detach().cpu().item()) * valid_weight
            total_tokens += valid_weight
            total_correct += float(correct.detach().cpu().item())
            for key in ("event_rate", "active_fraction", "coherence", "router_sparsity"):
                scalar = _scalarize(output.get(key))
                if scalar is not None:
                    aux_totals[key] = aux_totals.get(key, 0.0) + (scalar * valid_weight)

    if total_tokens <= 0.0:
        raise ValueError("Evaluation produced zero valid tokens.")

    loss = total_nll / total_tokens
    result = {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20.0)),
        "bits_per_byte": loss / math.log(2.0),
        "token_accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
    }
    for key, total in aux_totals.items():
        result[key] = total / total_tokens
    return result


def _cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


@dataclass
class RunSummary:
    model: str
    seed: int
    params: int
    initial_val_loss: float
    best_val_loss: float
    best_val_bits_per_byte: float
    best_val_perplexity: float
    test_loss: float
    test_bits_per_byte: float
    test_perplexity: float
    test_token_accuracy: float
    best_step: int
    max_updates: int
    eval_interval: int
    batch_size: int
    seq_len: int
    total_train_tokens: int
    tokens_per_sec: float
    runtime_sec: float
    aux_metrics: dict[str, float]
    curve: list[dict[str, float]]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "causal_lm_runs"))
    parser.add_argument("--models", nargs="+", default=["gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--raw-sample-relative-path", default="raw/finewebedu_sample_500k.jsonl")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=128)
    parser.add_argument("--eval-stride", type=int, default=64)
    parser.add_argument("--max-train-bytes", type=int, default=None)
    parser.add_argument("--max-eval-bytes", type=int, default=262144)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--context-dim", type=int, default=4)
    parser.add_argument("--width-scale", type=float, default=1.0)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-updates", type=int, default=240)
    parser.add_argument("--eval-interval", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_causal_lm_suite(
        root,
        spec=DataSpec(
            seq_len=args.seq_len,
            train_stride=args.train_stride,
            eval_stride=args.eval_stride,
            context_dim=args.context_dim,
            max_train_bytes=args.max_train_bytes,
            max_eval_bytes=args.max_eval_bytes,
            raw_sample_relative_path=args.raw_sample_relative_path,
        ),
    )
    data_root = root / "causal_lm_data"
    payloads = {
        split: torch.load(data_root / f"{split}.pt", map_location="cpu")
        for split in ("train", "val", "test")
    }
    train_loader = DataLoader(PackedTensorDataset(payloads["train"]), batch_size=args.train_batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(PackedTensorDataset(payloads["val"]), batch_size=args.eval_batch_size, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(PackedTensorDataset(payloads["test"]), batch_size=args.eval_batch_size, shuffle=False, collate_fn=_collate)

    model_specs = get_causal_lm_specs(
        vocab_size=int(manifest["vocab_size"]),
        max_seq_len=args.seq_len,
        embed_dim=args.embed_dim,
        context_dim=args.context_dim,
        width_scale=args.width_scale,
        architectures=args.models,
    )

    rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    for model_name in args.models:
        spec = model_specs[model_name]
        for seed in args.seeds:
            _set_seed(seed)
            model = spec.build_model().to(args.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            train_iter = _cycle(train_loader)
            total_train_tokens = 0
            curve: list[dict[str, float]] = []
            best_state: dict[str, Tensor] | None = None
            best_val: dict[str, float] | None = None
            best_step = 0
            running_loss = 0.0
            running_tokens = 0.0
            started = time.perf_counter()

            initial_val = evaluate_model(model, val_loader, args.device, max_batches=args.max_val_batches)
            curve.append({"step": 0, "tokens_seen": 0, "train_loss": float("nan"), **initial_val})
            best_val = initial_val
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

            for step in range(1, args.max_updates + 1):
                batch = next(train_iter).to(args.device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                output = model(batch.input_ids, batch.context)
                loss, weight = _masked_next_token_loss(output["logits"], batch.target_ids, batch.loss_mask)
                total_loss = loss
                regularizer_scalar = _scalarize(output.get(spec.regularizer_key))
                if regularizer_scalar is not None and spec.regularizer_scale > 0.0:
                    total_loss = total_loss + (spec.regularizer_scale * float(regularizer_scalar))
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()

                valid_tokens = int(weight.detach().cpu().item())
                total_train_tokens += valid_tokens
                running_loss += float(loss.detach().cpu().item()) * valid_tokens
                running_tokens += valid_tokens

                if step % args.eval_interval == 0 or step == args.max_updates:
                    val_metrics = evaluate_model(model, val_loader, args.device, max_batches=args.max_val_batches)
                    train_loss = running_loss / max(1.0, running_tokens)
                    point = {
                        "step": step,
                        "tokens_seen": total_train_tokens,
                        "train_loss": train_loss,
                        **val_metrics,
                    }
                    curve.append(point)
                    curve_rows.append({"model": model_name, "seed": seed, **point})
                    running_loss = 0.0
                    running_tokens = 0.0
                    if val_metrics["loss"] < best_val["loss"]:
                        best_val = val_metrics
                        best_step = step
                        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

            runtime = time.perf_counter() - started
            if best_state is not None:
                model.load_state_dict(best_state)
            test_metrics = evaluate_model(model, test_loader, args.device, max_batches=args.max_test_batches)
            params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
            aux_metrics = {
                key: float(test_metrics[key])
                for key in ("event_rate", "active_fraction", "coherence", "router_sparsity")
                if key in test_metrics
            }
            summary = RunSummary(
                model=model_name,
                seed=seed,
                params=params,
                initial_val_loss=float(initial_val["loss"]),
                best_val_loss=float(best_val["loss"]),
                best_val_bits_per_byte=float(best_val["bits_per_byte"]),
                best_val_perplexity=float(best_val["perplexity"]),
                test_loss=float(test_metrics["loss"]),
                test_bits_per_byte=float(test_metrics["bits_per_byte"]),
                test_perplexity=float(test_metrics["perplexity"]),
                test_token_accuracy=float(test_metrics["token_accuracy"]),
                best_step=int(best_step),
                max_updates=int(args.max_updates),
                eval_interval=int(args.eval_interval),
                batch_size=int(args.train_batch_size),
                seq_len=int(args.seq_len),
                total_train_tokens=int(total_train_tokens),
                tokens_per_sec=float(total_train_tokens / max(runtime, 1.0e-6)),
                runtime_sec=float(runtime),
                aux_metrics=aux_metrics,
                curve=curve,
            )
            (output_dir / f"{model_name}_seed{seed}.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "params": params,
                    "initial_val_loss": initial_val["loss"],
                    "best_val_loss": best_val["loss"],
                    "best_val_bits_per_byte": best_val["bits_per_byte"],
                    "test_loss": test_metrics["loss"],
                    "test_bits_per_byte": test_metrics["bits_per_byte"],
                    "test_perplexity": test_metrics["perplexity"],
                    "test_token_accuracy": test_metrics["token_accuracy"],
                    "best_step": best_step,
                    "total_train_tokens": total_train_tokens,
                    "tokens_per_sec": summary.tokens_per_sec,
                    "runtime_sec": runtime,
                    **aux_metrics,
                }
            )

    aggregates: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), []).append(row)
    for model_name, model_rows in by_model.items():
        def mean(key: str) -> float:
            return float(sum(float(row[key]) for row in model_rows) / len(model_rows))

        aggregates.append(
            {
                "model": model_name,
                "runs": len(model_rows),
                "mean_params": mean("params"),
                "mean_initial_val_loss": mean("initial_val_loss"),
                "mean_best_val_loss": mean("best_val_loss"),
                "mean_best_val_bits_per_byte": mean("best_val_bits_per_byte"),
                "mean_test_loss": mean("test_loss"),
                "mean_test_bits_per_byte": mean("test_bits_per_byte"),
                "mean_test_perplexity": mean("test_perplexity"),
                "mean_test_token_accuracy": mean("test_token_accuracy"),
                "mean_best_step": mean("best_step"),
                "mean_tokens_per_sec": mean("tokens_per_sec"),
                "mean_runtime_sec": mean("runtime_sec"),
                "mean_loss_drop": mean("initial_val_loss") - mean("best_val_loss"),
            }
        )
    aggregates.sort(key=lambda row: row["mean_test_loss"])

    report = {
        "suite_name": "finewebedu_byte_causal_lm_v1",
        "manifest": manifest,
        "models": args.models,
        "seeds": args.seeds,
        "rows": rows,
        "aggregates": aggregates,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(output_dir / "summary.csv", rows)
    _write_csv(output_dir / "curve.csv", curve_rows)

    lines = [
        "# FineWebEdu Byte Causal LM Benchmark",
        "",
        f"- models: {', '.join(args.models)}",
        f"- seeds: {', '.join(str(seed) for seed in args.seeds)}",
        f"- seq_len: {args.seq_len}",
        f"- max_updates: {args.max_updates}",
        f"- eval_interval: {args.eval_interval}",
        "",
        "## Ranking by Mean Test Loss",
        "",
    ]
    for row in aggregates:
        lines.append(
            f"- {row['model']}: test_loss={row['mean_test_loss']:.4f}, "
            f"bpb={row['mean_test_bits_per_byte']:.4f}, ppl={row['mean_test_perplexity']:.2f}, "
            f"loss_drop={row['mean_loss_drop']:.4f}, tokens/sec={row['mean_tokens_per_sec']:.1f}"
        )
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
