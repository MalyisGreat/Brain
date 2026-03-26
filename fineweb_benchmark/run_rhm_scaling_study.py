from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_data import BYTE_OFFSET, CausalLMSpec as DataSpec
from fineweb_benchmark.causal_lm_data import PAD_ID, build_causal_lm_suite
from fineweb_benchmark.causal_lm_models import BaseByteCausalLM, GRUByteLM, RHMByteLM, TokenReadout
from rhm_relation_memory_variant_lab.variant_models import (
    ChunkedVariantRHMModel,
    VARIANT_SPECS,
    VariantRHMModel,
)


CORPUS_FILES = {
    "fineweb_edu": "raw/finewebedu_sample-10BT_750k.jsonl",
    "tinystories": "raw/tinystories_750k.jsonl",
    "wikitext": "raw/wikitext103_raw_750k.jsonl",
    "ultrachat": "raw/ultrachat_200k_750k.jsonl",
}

MODEL_COLORS = {
    "gru": "#1f77b4",
    "transformer": "#ff7f0e",
    "rhm_base": "#2ca02c",
    "rhm_best": "#d62728",
}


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


def _scaled_int(base: int, scale: float, *, minimum: int = 1) -> int:
    return max(minimum, int(round(base * scale)))


def _masked_next_token_loss(logits: Tensor, targets: Tensor, loss_mask: Tensor) -> tuple[Tensor, Tensor]:
    vocab_size = int(logits.shape[-1])
    losses = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none")
    weights = loss_mask.reshape(-1)
    total_weight = weights.sum().clamp_min(1.0)
    return (losses * weights).sum() / total_weight, total_weight


def _scalarize(value: Any) -> float | None:
    if isinstance(value, Tensor) and value.numel() == 1:
        return float(value.detach().cpu().item())
    if isinstance(value, (float, int)):
        return float(value)
    return None


class TransformerByteLM(BaseByteCausalLM):
    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        embed_dim: int,
        context_dim: int,
        width_scale: float,
    ) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        model_dim = _scaled_int(64, width_scale, minimum=32)
        ff_dim = max(128, model_dim * 4)
        num_layers = max(2, int(round(2 * max(1.0, width_scale))))
        num_heads = 4 if model_dim % 4 == 0 else 2
        self.input_proj = nn.Linear(embed_dim, model_dim) if model_dim != embed_dim else nn.Identity()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=0.05,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.readout = TokenReadout(model_dim, max(64, model_dim * 2), vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.input_proj(self.embed(input_ids))
        seq_len = seq.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=seq.device, dtype=torch.bool), diagonal=1)
        padding_mask = input_ids == PAD_ID
        encoded = self.encoder(seq, mask=causal_mask, src_key_padding_mask=padding_mask)
        zero = torch.zeros((), device=seq.device, dtype=seq.dtype)
        return {
            "logits": self.readout(encoded),
            "event_rate": zero,
            "active_fraction": zero,
            "coherence": zero,
            "router_sparsity": zero,
        }


class VariantRHMByteLM(BaseByteCausalLM):
    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        embed_dim: int,
        context_dim: int,
        width_scale: float,
        variant_name: str,
    ) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        base_spec = VARIANT_SPECS[variant_name]
        hidden_size = int(base_spec.hidden_size or _scaled_int(48, width_scale, minimum=32))
        scaled_spec = replace(
            base_spec,
            hidden_size=hidden_size,
            num_entities=_scaled_int(int(base_spec.num_entities or 8), width_scale, minimum=4),
            num_relation_cells=_scaled_int(int(base_spec.num_relation_cells or 8), width_scale, minimum=4),
            role_dim=_scaled_int(int(base_spec.role_dim or 8), width_scale, minimum=4),
        )
        model_cls: type[VariantRHMModel] = ChunkedVariantRHMModel if scaled_spec.chunk_memory_updates else VariantRHMModel
        self.core = model_cls(
            input_size=embed_dim,
            context_size=context_dim,
            spec=scaled_spec,
            hidden_size=hidden_size,
            num_entities=int(scaled_spec.num_entities or 8),
            num_relation_cells=int(scaled_spec.num_relation_cells or 8),
            num_roles=3,
        )
        self.readout = TokenReadout((hidden_size * 2) + 2, max(64, hidden_size * 2), vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq), return_sequence_features=True)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
            "coherence": output["coherence"],
            "router_sparsity": output["router_sparsity"],
        }


def _build_model(
    *,
    model_name: str,
    vocab_size: int,
    seq_len: int,
    embed_dim: int,
    context_dim: int,
    width_scale: float,
    best_variant: str,
) -> nn.Module:
    if model_name == "gru":
        return GRUByteLM(
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            embed_dim=embed_dim,
            context_dim=context_dim,
            width_scale=width_scale,
        )
    if model_name == "transformer":
        return TransformerByteLM(
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            embed_dim=embed_dim,
            context_dim=context_dim,
            width_scale=width_scale,
        )
    if model_name == "rhm_base":
        return RHMByteLM(
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            embed_dim=embed_dim,
            context_dim=context_dim,
            width_scale=width_scale,
        )
    if model_name == "rhm_best":
        return VariantRHMByteLM(
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            embed_dim=embed_dim,
            context_dim=context_dim,
            width_scale=width_scale,
            variant_name=best_variant,
        )
    raise KeyError(f"unknown model: {model_name}")


def _load_suite(
    *,
    root: Path,
    cache_dir: Path,
    raw_sample_relative_path: str,
    seq_len: int,
    context_dim: int,
    max_train_bytes: int | None,
    max_eval_bytes: int,
) -> tuple[dict[str, Any], DataLoader, DataLoader, DataLoader]:
    manifest = build_causal_lm_suite(
        root,
        output_dir=cache_dir,
        spec=DataSpec(
            seq_len=seq_len,
            train_stride=seq_len,
            eval_stride=seq_len,
            context_dim=context_dim,
            max_train_bytes=max_train_bytes,
            max_eval_bytes=max_eval_bytes,
            raw_sample_relative_path=raw_sample_relative_path,
        ),
    )
    payloads = {split: torch.load(cache_dir / f"{split}.pt", map_location="cpu") for split in ("train", "val", "test")}
    train_loader = DataLoader(PackedTensorDataset(payloads["train"]), batch_size=16, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(PackedTensorDataset(payloads["val"]), batch_size=32, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(PackedTensorDataset(payloads["test"]), batch_size=32, shuffle=False, collate_fn=_collate)
    return manifest, train_loader, val_loader, test_loader


def evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0.0
    total_correct = 0.0
    aux_totals: dict[str, float] = {}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch.input_ids, batch.context)
            loss, weight = _masked_next_token_loss(output["logits"], batch.target_ids, batch.loss_mask)
            preds = output["logits"].argmax(dim=-1)
            correct = ((preds == batch.target_ids) * (batch.loss_mask > 0.0)).float().sum()
            valid = float(weight.detach().cpu().item())
            total_nll += float(loss.detach().cpu().item()) * valid
            total_tokens += valid
            total_correct += float(correct.detach().cpu().item())
            for key in ("event_rate", "active_fraction", "coherence", "router_sparsity"):
                scalar = _scalarize(output.get(key))
                if scalar is not None:
                    aux_totals[key] = aux_totals.get(key, 0.0) + (scalar * valid)
    loss = total_nll / max(total_tokens, 1.0)
    result = {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20.0)),
        "bits_per_byte": loss / math.log(2.0),
        "token_accuracy": total_correct / max(total_tokens, 1.0),
    }
    for key, value in aux_totals.items():
        result[key] = value / max(total_tokens, 1.0)
    return result


def _cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _decode_bytes(token_ids: list[int]) -> str:
    payload = bytes(max(0, token - BYTE_OFFSET) for token in token_ids if token > PAD_ID)
    return payload.decode("utf-8", errors="ignore")


def _load_prompt(corpus_path: Path, max_chars: int = 96) -> str:
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if text:
                return text[:max_chars]
    raise ValueError(f"no prompt found in {corpus_path}")


def generate_example(
    *,
    model: nn.Module,
    prompt: str,
    seq_len: int,
    device: str,
    max_new_tokens: int = 80,
) -> str:
    model.eval()
    tokens = [int(value) + BYTE_OFFSET for value in prompt.encode("utf-8", errors="ignore")]
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = tokens[-seq_len:]
            padded = ([PAD_ID] * max(0, seq_len - len(context))) + context[-seq_len:]
            input_ids = torch.tensor([padded], dtype=torch.long, device=device)
            output = model(input_ids, None)
            next_token = int(output["logits"][0, -1].argmax().item())
            tokens.append(next_token)
    return _decode_bytes(tokens)


def _fit_loglog(xs: list[float], ys: list[float]) -> dict[str, float] | None:
    pairs = [(x, y) for x, y in zip(xs, ys, strict=False) if x > 0.0 and y > 0.0]
    if len(pairs) < 2:
        return None
    lx = np.log([pair[0] for pair in pairs])
    ly = np.log([pair[1] for pair in pairs])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(1.0 - (ss_res / max(ss_tot, 1.0e-9))),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_param_scaling(rows: list[dict[str, Any]], output_path: Path) -> None:
    corpora = ["fineweb_edu", "tinystories"]
    fig, axes = plt.subplots(1, len(corpora), figsize=(14, 5), constrained_layout=True)
    for axis, corpus in zip(np.atleast_1d(axes), corpora, strict=False):
        corpus_rows = [row for row in rows if row["study"] == "param" and row["corpus"] == corpus]
        for model in sorted({row["model"] for row in corpus_rows}):
            model_rows = sorted((row for row in corpus_rows if row["model"] == model), key=lambda row: row["params"])
            axis.plot(
                [row["params"] for row in model_rows],
                [row["best_val_loss"] for row in model_rows],
                marker="o",
                color=MODEL_COLORS[model],
                label=model,
            )
        axis.set_xscale("log")
        axis.set_title(corpus)
        axis.set_xlabel("Parameters")
        axis.set_ylabel("Best validation loss")
        axis.grid(alpha=0.25)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_data_scaling(rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    data_rows = [row for row in rows if row["study"] == "data" and row["corpus"] == "fineweb_edu"]
    for model in sorted({row["model"] for row in data_rows}):
        model_rows = sorted((row for row in data_rows if row["model"] == model), key=lambda row: row["train_bytes"])
        ax.plot(
            [row["train_bytes"] for row in model_rows],
            [row["best_val_loss"] for row in model_rows],
            marker="o",
            color=MODEL_COLORS[model],
            label=model,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Training bytes")
    ax.set_ylabel("Best validation loss")
    ax.set_title("FineWebEdu data scaling")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_domain_generalization(rows: list[dict[str, Any]], output_path: Path) -> None:
    corpora = ["fineweb_edu", "tinystories", "wikitext", "ultrachat"]
    models = ["gru", "transformer", "rhm_base", "rhm_best"]
    x = np.arange(len(corpora))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for idx, model in enumerate(models):
        model_rows = [
            next(row for row in rows if row["study"] == "domain" and row["corpus"] == corpus and row["model"] == model)
            for corpus in corpora
        ]
        ax.bar(
            x + ((idx - 1.5) * width),
            [row["best_val_loss"] for row in model_rows],
            width=width,
            color=MODEL_COLORS[model],
            label=model,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(corpora, rotation=15)
    ax.set_ylabel("Best validation loss")
    ax.set_title("Cross-domain comparison")
    ax.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_efficiency_frontier(rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    frontier_rows = [row for row in rows if row["study"] == "param" and row["corpus"] == "fineweb_edu"]
    for model in sorted({row["model"] for row in frontier_rows}):
        model_rows = [row for row in frontier_rows if row["model"] == model]
        ax.scatter(
            [row["tokens_per_sec"] for row in model_rows],
            [row["best_val_loss"] for row in model_rows],
            color=MODEL_COLORS[model],
            label=model,
        )
    ax.set_xlabel("Tokens / sec")
    ax.set_ylabel("Best validation loss")
    ax.set_title("Efficiency frontier on FineWebEdu")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_learning_curves(curve_map: dict[str, list[dict[str, float]]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for model, curve in curve_map.items():
        ax.plot(
            [point["step"] for point in curve],
            [point["loss"] for point in curve],
            marker="o",
            label=model,
            color=MODEL_COLORS[model],
        )
    ax.set_xlabel("Update step")
    ax.set_ylabel("Validation loss")
    ax.set_title("FineWebEdu medium-budget learning curves")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaling study for the current best RHM variant against common baselines.")
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark\\rhm_scaling_study_20260325")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--context-dim", type=int, default=4)
    parser.add_argument("--max-updates", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--param-widths", nargs="+", type=float, default=[0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--data-bytes", nargs="+", type=int, default=[150000, 300000, 600000, 1200000])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    cache_dir = output_dir / "cached_suites"
    plots_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    current_best = json.loads((root.parent / "rhm_relation_memory_variant_lab" / "current_best.json").read_text(encoding="utf-8"))
    best_variant = str(current_best["best_variant_name"])
    models = ["gru", "transformer", "rhm_base", "rhm_best"]

    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    scaling_fits: list[dict[str, Any]] = []
    curve_map: dict[str, list[dict[str, float]]] = {}
    run_cache: dict[tuple[str, str, float, int | None], dict[str, Any]] = {}

    def run_one(
        *,
        study: str,
        corpus: str,
        model_name: str,
        width_scale: float,
        train_bytes: int | None,
        collect_example: bool = False,
    ) -> dict[str, Any]:
        key = (corpus, model_name, width_scale, train_bytes)
        if key in run_cache:
            return run_cache[key]

        raw_rel = CORPUS_FILES[corpus]
        suite_dir = cache_dir / f"{corpus}_bytes{train_bytes if train_bytes is not None else 'all'}_seq{args.seq_len}"
        manifest, train_loader, val_loader, test_loader = _load_suite(
            root=root,
            cache_dir=suite_dir,
            raw_sample_relative_path=raw_rel,
            seq_len=args.seq_len,
            context_dim=args.context_dim,
            max_train_bytes=train_bytes,
            max_eval_bytes=131072,
        )

        _set_seed(args.seed)
        model = _build_model(
            model_name=model_name,
            vocab_size=int(manifest["vocab_size"]),
            seq_len=args.seq_len,
            embed_dim=args.embed_dim,
            context_dim=args.context_dim,
            width_scale=width_scale,
            best_variant=best_variant,
        ).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        train_iter = _cycle(train_loader)
        curve: list[dict[str, float]] = []
        best_state: dict[str, Tensor] | None = None
        best_val: dict[str, float] | None = None
        best_step = 0
        total_train_tokens = 0
        started = time.perf_counter()

        initial_val = evaluate_model(model, val_loader, args.device)
        curve.append({"step": 0, **initial_val})
        best_val = initial_val
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        for step in range(1, args.max_updates + 1):
            batch = next(train_iter).to(args.device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            output = model(batch.input_ids, batch.context)
            loss, weight = _masked_next_token_loss(output["logits"], batch.target_ids, batch.loss_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            total_train_tokens += int(weight.detach().cpu().item())

            if step % args.eval_interval == 0 or step == args.max_updates:
                metrics = evaluate_model(model, val_loader, args.device)
                curve.append({"step": step, **metrics})
                if metrics["loss"] < best_val["loss"]:
                    best_val = metrics
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        runtime = time.perf_counter() - started
        if best_state is not None:
            model.load_state_dict(best_state)
        test_metrics = evaluate_model(model, test_loader, args.device)
        params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

        result = {
            "study": study,
            "corpus": corpus,
            "model": model_name,
            "variant_name": best_variant if model_name == "rhm_best" else model_name,
            "width_scale": width_scale,
            "train_bytes": train_bytes if train_bytes is not None else int(manifest["splits"]["train"]["bytes"]),
            "params": int(params),
            "best_step": int(best_step),
            "best_val_loss": float(best_val["loss"]),
            "best_val_bpb": float(best_val["bits_per_byte"]),
            "best_val_ppl": float(best_val["perplexity"]),
            "test_loss": float(test_metrics["loss"]),
            "test_bpb": float(test_metrics["bits_per_byte"]),
            "test_ppl": float(test_metrics["perplexity"]),
            "test_token_accuracy": float(test_metrics["token_accuracy"]),
            "tokens_per_sec": float(total_train_tokens / max(runtime, 1.0e-6)),
            "runtime_sec": float(runtime),
            "event_rate": float(test_metrics.get("event_rate", 0.0)),
            "active_fraction": float(test_metrics.get("active_fraction", 0.0)),
            "coherence": float(test_metrics.get("coherence", 0.0)),
            "router_sparsity": float(test_metrics.get("router_sparsity", 0.0)),
            "curve": curve,
        }
        run_cache[key] = result

        if collect_example:
            prompt = _load_prompt(root / raw_rel)
            generated = generate_example(model=model, prompt=prompt, seq_len=args.seq_len, device=args.device)
            examples.append(
                {
                    "corpus": corpus,
                    "model": model_name,
                    "width_scale": width_scale,
                    "train_bytes": result["train_bytes"],
                    "prompt": prompt,
                    "generated": generated,
                }
            )

        return result

    total_runs = (len(args.param_widths) * 2 * len(models)) + (len(args.data_bytes) * len(models)) + (2 * len(models))
    completed = 0
    started_all = time.perf_counter()

    def run_and_record(**kwargs: Any) -> None:
        nonlocal completed
        completed += 1
        elapsed = time.perf_counter() - started_all
        avg = elapsed / completed if completed else 0.0
        eta = avg * max(0, total_runs - completed)
        print(
            f"[{completed:02d}/{total_runs:02d}] {kwargs['study']} {kwargs['corpus']} {kwargs['model_name']} "
            f"w={kwargs['width_scale']} bytes={kwargs['train_bytes']} | elapsed={elapsed/60:.1f}m | eta={eta/60:.1f}m",
            flush=True,
        )
        rows.append(run_one(**kwargs))

    medium_bytes = 600000

    for corpus in ("fineweb_edu", "tinystories"):
        for width in args.param_widths:
            for model_name in models:
                run_and_record(
                    study="param",
                    corpus=corpus,
                    model_name=model_name,
                    width_scale=float(width),
                    train_bytes=medium_bytes,
                    collect_example=(width == 1.0),
                )

    for train_bytes in args.data_bytes:
        for model_name in models:
            run_and_record(
                study="data",
                corpus="fineweb_edu",
                model_name=model_name,
                width_scale=1.0,
                train_bytes=int(train_bytes),
                collect_example=False,
            )

    for corpus in ("wikitext", "ultrachat"):
        for model_name in models:
            run_and_record(
                study="domain",
                corpus=corpus,
                model_name=model_name,
                width_scale=1.0,
                train_bytes=medium_bytes,
                collect_example=True,
            )

    for model_name in models:
        reused = run_cache[("fineweb_edu", model_name, 1.0, medium_bytes)]
        domain_row = dict(reused)
        domain_row["study"] = "domain"
        rows.append(domain_row)
        curve_map[model_name] = reused["curve"]

        reused_ts = run_cache[("tinystories", model_name, 1.0, medium_bytes)]
        ts_row = dict(reused_ts)
        ts_row["study"] = "domain"
        rows.append(ts_row)

    for corpus in ("fineweb_edu", "tinystories"):
        for model_name in models:
            corpus_rows = [row for row in rows if row["study"] == "param" and row["corpus"] == corpus and row["model"] == model_name]
            fit = _fit_loglog([row["params"] for row in corpus_rows], [row["best_val_loss"] for row in corpus_rows])
            if fit is not None:
                scaling_fits.append({"fit_type": "param", "corpus": corpus, "model": model_name, **fit})

    for model_name in models:
        data_rows = [row for row in rows if row["study"] == "data" and row["corpus"] == "fineweb_edu" and row["model"] == model_name]
        fit = _fit_loglog([row["train_bytes"] for row in data_rows], [row["best_val_loss"] for row in data_rows])
        if fit is not None:
            scaling_fits.append({"fit_type": "data", "corpus": "fineweb_edu", "model": model_name, **fit})

    rows_sorted = sorted(rows, key=lambda row: (row["study"], row["corpus"], row["model"], row["width_scale"], row["train_bytes"]))
    summary = {
        "study_name": "rhm_scaling_study_20260325",
        "best_variant": best_variant,
        "models": models,
        "param_widths": args.param_widths,
        "data_bytes": args.data_bytes,
        "rows": rows_sorted,
        "scaling_fits": scaling_fits,
        "examples": examples,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output_dir / "metrics.csv", [{key: value for key, value in row.items() if key != "curve"} for row in rows_sorted])
    (output_dir / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    _plot_param_scaling(rows_sorted, plots_dir / "param_scaling.png")
    _plot_data_scaling(rows_sorted, plots_dir / "data_scaling.png")
    _plot_domain_generalization(rows_sorted, plots_dir / "domain_generalization.png")
    _plot_efficiency_frontier(rows_sorted, plots_dir / "efficiency_frontier.png")
    _plot_learning_curves(curve_map, plots_dir / "learning_curves_fineweb.png")

    best_by_domain = {}
    for corpus in ("fineweb_edu", "tinystories", "wikitext", "ultrachat"):
        domain_rows = [row for row in rows_sorted if row["study"] == "domain" and row["corpus"] == corpus]
        best_by_domain[corpus] = min(domain_rows, key=lambda row: row["best_val_loss"])

    lines = [
        "# RHM Scaling Study",
        "",
        f"- best variant tested: `{best_variant}`",
        f"- models: {', '.join(models)}",
        f"- param widths: {', '.join(str(value) for value in args.param_widths)}",
        f"- data bytes: {', '.join(str(value) for value in args.data_bytes)}",
        f"- max updates per run: {args.max_updates}",
        "",
        "## Main Findings",
        "",
    ]
    for corpus, row in best_by_domain.items():
        lines.append(
            f"- On `{corpus}`, the best fixed-width model was `{row['model']}` with val loss `{row['best_val_loss']:.4f}` and `{row['tokens_per_sec']:.1f}` tokens/sec."
        )
    lines.extend(["", "## Scaling Fits", ""])
    for fit in scaling_fits:
        lines.append(f"- {fit['fit_type']} | {fit['corpus']} | {fit['model']}: slope={fit['slope']:.4f}, r2={fit['r2']:.3f}")
    lines.extend(["", "## Example Outputs", ""])
    for example in examples:
        lines.append(f"### {example['corpus']} | {example['model']}")
        lines.append("")
        lines.append("Prompt:")
        lines.append("```text")
        lines.append(example["prompt"])
        lines.append("```")
        lines.append("Completion:")
        lines.append("```text")
        lines.append(example["generated"])
        lines.append("```")
        lines.append("")

    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
