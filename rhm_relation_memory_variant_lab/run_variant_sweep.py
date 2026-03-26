from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_data import CausalLMSpec as DataSpec
from fineweb_benchmark.causal_lm_data import build_causal_lm_suite
from fineweb_benchmark.causal_lm_models import BaseByteCausalLM, TokenReadout
from rhm_relation_memory.rhm_model import (
    ResonantHypergraphMemoryModel,
    generate_async_binding_data,
    generate_role_completion_data,
    set_seed,
)
from rhm_relation_memory_variant_lab.variant_models import VARIANT_SPECS, build_variant_model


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


class BaselineRHMByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        self.hidden_size = 48
        self.core = ResonantHypergraphMemoryModel(
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=48,
            num_entities=12,
            num_relation_cells=16,
            num_bands=2,
        )
        self.readout = TokenReadout((48 * 2) + 2, 96, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None, *, return_diagnostics: bool = False) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq), return_sequence_features=True, return_diagnostics=return_diagnostics)
        payload = {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
            "coherence": output["coherence"],
            "router_sparsity": output["router_sparsity"],
        }
        if return_diagnostics:
            payload["diagnostics"] = output["diagnostics"]
        return payload


class VariantRHMByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, variant_name: str) -> None:
        spec = VARIANT_SPECS[variant_name]
        hidden_size = int(spec.hidden_size or 48)
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        self.hidden_size = hidden_size
        self.core = build_variant_model(
            variant_name,
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=hidden_size,
            num_entities=int(spec.num_entities or 12),
            num_relation_cells=int(spec.num_relation_cells or 16),
        )
        self.readout = TokenReadout((hidden_size * 2) + 2, max(64, hidden_size * 2), vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None, *, return_diagnostics: bool = False) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq), return_sequence_features=True, return_diagnostics=return_diagnostics)
        payload = {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
            "coherence": output["coherence"],
            "router_sparsity": output["router_sparsity"],
        }
        if return_diagnostics:
            payload["diagnostics"] = output["diagnostics"]
        return payload


def _masked_next_token_loss(logits: Tensor, targets: Tensor, loss_mask: Tensor) -> tuple[Tensor, Tensor]:
    vocab_size = int(logits.shape[-1])
    losses = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none")
    weights = loss_mask.reshape(-1)
    total_weight = weights.sum().clamp_min(1.0)
    return (losses * weights).sum() / total_weight, total_weight


def _evaluate_lm(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0.0
    aux_totals: dict[str, float] = {}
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
            for key in ("event_rate", "active_fraction", "coherence", "router_sparsity"):
                aux_totals[key] = aux_totals.get(key, 0.0) + (float(output[key].item()) * w)
    return {
        "loss": total_loss / max(total_weight, 1.0),
        "token_accuracy": total_correct / max(total_weight, 1.0),
        **{key: value / max(total_weight, 1.0) for key, value in aux_totals.items()},
    }


def _diagnostic_snapshot(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    input_ids, _, _, context = next(iter(loader))
    del context
    with torch.no_grad():
        output = model(input_ids.to(device), None, return_diagnostics=True)
    diagnostics = output["diagnostics"]
    payload = {
        "read_focus_mean": float(diagnostics["read_focus_trace"].mean().item()),
        "role_focus_mean": float(diagnostics["role_focus_trace"].mean().item()),
        "role_address_abs_mean": float(diagnostics["role_address_trace"].abs().mean().item()),
        "write_gate_mean": float(diagnostics["write_gate_trace"].mean().item()),
        "retention_mean": float(diagnostics["retention_trace"].mean().item()),
        "stale_write_mean": float(diagnostics["stale_write_trace"].mean().item()),
    }
    if "relation_gate_trace" in diagnostics:
        payload["relation_gate_mean"] = float(diagnostics["relation_gate_trace"].mean().item())
        payload["recency_mean"] = float(diagnostics["recency_trace"].mean().item())
    return payload


def _load_lm_loaders(root: Path, raw_sample_relative_path: str, seq_len: int = 96, max_eval_bytes: int = 65536) -> tuple[dict[str, Any], DataLoader, DataLoader]:
    manifest = build_causal_lm_suite(
        root,
        output_dir=root / "variant_causal_lm_data" / Path(raw_sample_relative_path).stem,
        spec=DataSpec(
            seq_len=seq_len,
            train_stride=seq_len,
            eval_stride=seq_len,
            context_dim=4,
            max_eval_bytes=max_eval_bytes,
            raw_sample_relative_path=raw_sample_relative_path,
        ),
    )
    data_root = root / "variant_causal_lm_data" / Path(raw_sample_relative_path).stem
    train_payload = torch.load(data_root / "train.pt", map_location="cpu")
    val_payload = torch.load(data_root / "val.pt", map_location="cpu")
    train_loader = DataLoader(LMBatchDataset(train_payload), batch_size=16, shuffle=True)
    val_loader = DataLoader(LMBatchDataset(val_payload), batch_size=16, shuffle=False)
    return manifest, train_loader, val_loader


def run_lm_probe(*, root: Path, model_name: str, device: str, max_updates: int = 10, eval_interval: int = 5) -> dict[str, Any]:
    set_seed(0)
    manifest, train_loader, val_loader = _load_lm_loaders(root, "raw/finewebedu_sample-10BT_750k.jsonl")
    if model_name == "baseline_current":
        model = BaselineRHMByteLM(vocab_size=int(manifest["vocab_size"]), max_seq_len=96, embed_dim=64, context_dim=4).to(device)
        variant_payload: dict[str, Any] = {"name": "baseline_current"}
    else:
        model = VariantRHMByteLM(vocab_size=int(manifest["vocab_size"]), max_seq_len=96, embed_dim=64, context_dim=4, variant_name=model_name).to(device)
        variant_payload = asdict(VARIANT_SPECS[model_name])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = iter(train_loader)
    curve: list[dict[str, Any]] = []
    start = time.perf_counter()

    initial_eval = _evaluate_lm(model, val_loader, device)
    initial_diag = _diagnostic_snapshot(model, val_loader, device)
    curve.append({"step": 0, **initial_eval, **{f"diag_{k}": v for k, v in initial_diag.items()}})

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
            evaluation = _evaluate_lm(model, val_loader, device)
            diagnostics = _diagnostic_snapshot(model, val_loader, device)
            curve.append({"step": step, **evaluation, **{f"diag_{k}": v for k, v in diagnostics.items()}})

    best_row = min(curve[1:], key=lambda row: row["loss"])
    return {
        "variant": model_name,
        "variant_spec": variant_payload,
        "runtime_sec": time.perf_counter() - start,
        "curve": curve,
        "best_val_loss": float(best_row["loss"]),
        "final_token_accuracy": float(curve[-1]["token_accuracy"]),
        "final_event_rate": float(curve[-1]["event_rate"]),
        "final_active_fraction": float(curve[-1]["active_fraction"]),
        "final_coherence": float(curve[-1]["coherence"]),
        "final_router_sparsity": float(curve[-1]["router_sparsity"]),
    }


def _native_batch(task: str, split: str, device: str) -> tuple[Tensor, Tensor, Tensor]:
    n_samples = 256 if split == "train" else 96
    if task == "async_bind":
        return generate_async_binding_data(n_samples, seq_len=48, input_size=12, context_size=4, device=device)
    if task == "role_completion":
        return generate_role_completion_data(n_samples, seq_len=20, input_size=18, context_size=18, device=device)
    raise ValueError(f"unknown task: {task}")


def _native_model(model_name: str, task: str, device: str) -> nn.Module:
    if task == "async_bind":
        input_size = 12
        context_size = 4
    else:
        input_size = 18
        context_size = 18
    if model_name == "baseline_current":
        return ResonantHypergraphMemoryModel(
            input_size=input_size,
            context_size=context_size,
            hidden_size=48,
            num_entities=12,
            num_relation_cells=16,
            num_bands=2,
        ).to(device)
    return build_variant_model(model_name, input_size=input_size, context_size=context_size, hidden_size=48, num_entities=12, num_relation_cells=16).to(device)


def run_native_probe(*, model_name: str, task: str, device: str, epochs: int = 2) -> dict[str, Any]:
    set_seed(0)
    model = _native_model(model_name, task, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_x, train_context, train_y = _native_batch(task, "train", device)
    val_x, val_context, val_y = _native_batch(task, "val", device)
    train_loader = DataLoader(TensorDataset(train_x, train_context, train_y), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_context, val_y), batch_size=32, shuffle=False)
    curve: list[dict[str, Any]] = []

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

    curve.append({"epoch": 0, **evaluate()})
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
    return {"task": task, "curve": curve, "best_val_loss": float(best["loss"]), "final_accuracy": float(curve[-1]["accuracy"])}


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated RHM variant sweep.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lm-updates", type=int, default=10)
    parser.add_argument("--native-epochs", type=int, default=2)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = ["baseline_current", *VARIANT_SPECS.keys()]
    total_steps = len(variants) * 3
    started = time.perf_counter()
    completed = 0
    results: dict[str, Any] = {
        "baseline_reference": {"few_bands_best_val_loss": 3.0881, "few_bands_token_accuracy": 0.2210},
        "variants": [],
    }

    for variant_name in variants:
        for stage in ("lm", "async_bind", "role_completion"):
            elapsed = time.perf_counter() - started
            avg = elapsed / completed if completed else 55.0
            eta = avg * (total_steps - completed)
            print(
                f"[{completed:02d}/{total_steps:02d}] starting {variant_name}:{stage} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
                flush=True,
            )
            if stage == "lm":
                variant_result: dict[str, Any] = {"name": variant_name, "lm": run_lm_probe(root=args.root, model_name=variant_name, device=args.device, max_updates=args.lm_updates, eval_interval=max(1, args.lm_updates // 2))}
                results["variants"].append(variant_result)
            elif stage == "async_bind":
                results["variants"][-1]["async_bind"] = run_native_probe(model_name=variant_name, task="async_bind", device=args.device, epochs=args.native_epochs)
            else:
                results["variants"][-1]["role_completion"] = run_native_probe(model_name=variant_name, task="role_completion", device=args.device, epochs=args.native_epochs)
            completed += 1
            progress = {"completed": completed, "total": total_steps, "last": f"{variant_name}:{stage}"}
            (args.output_dir / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")

    results["variants"].sort(key=lambda row: row["lm"]["best_val_loss"])
    (args.output_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
