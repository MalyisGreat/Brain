from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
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
    GRUBinaryBaseline,
    ResonantHypergraphMemoryModel,
    generate_async_binding_data,
    generate_role_completion_data,
    set_seed,
)


CORPUS_FILES = {
    "fineweb_edu": "raw/finewebedu_sample-10BT_750k.jsonl",
    "wikitext": "raw/wikitext103_raw_750k.jsonl",
    "tinystories": "raw/tinystories_750k.jsonl",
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


class ProbingRHMByteLM(BaseByteCausalLM):
    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        embed_dim: int,
        context_dim: int,
        hidden_size: int = 48,
        num_entities: int = 12,
        num_relation_cells: int = 16,
        num_bands: int = 4,
        memory_read_scale: float = 1.0,
    ) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        self.hidden_size = hidden_size
        self.memory_read_scale = float(memory_read_scale)
        self.core = ResonantHypergraphMemoryModel(
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=hidden_size,
            num_entities=num_entities,
            num_relation_cells=num_relation_cells,
            num_bands=num_bands,
        )
        self.readout = TokenReadout((hidden_size * 2) + 2, max(48, hidden_size * 2), vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None, *, return_diagnostics: bool = False) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(
            seq,
            self.zero_context(seq),
            return_sequence_features=True,
            return_diagnostics=return_diagnostics,
            memory_read_scale=self.memory_read_scale,
        )
        result = {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
            "coherence": output["coherence"],
            "router_sparsity": output["router_sparsity"],
            "sequence_features": output["sequence_features"],
        }
        if return_diagnostics and "diagnostics" in output:
            result["diagnostics"] = output["diagnostics"]
        return result


def _masked_next_token_loss(logits: Tensor, targets: Tensor, loss_mask: Tensor) -> tuple[Tensor, Tensor]:
    vocab_size = int(logits.shape[-1])
    losses = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none")
    weights = loss_mask.reshape(-1)
    total_weight = weights.sum().clamp_min(1.0)
    return (losses * weights).sum() / total_weight, total_weight


def _global_grad_norm(parameters: list[nn.Parameter]) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        norm = float(param.grad.detach().data.norm(2).item())
        total += norm * norm
    return math.sqrt(total)


def _diagnostic_snapshot(model: ProbingRHMByteLM, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    input_ids, target_ids, loss_mask, context = next(iter(loader))
    del target_ids, loss_mask, context
    with torch.no_grad():
        output = model(input_ids.to(device), None, return_diagnostics=True)
    diagnostics = output["diagnostics"]
    seq = output["sequence_features"]
    memory_slice = seq[:, :, model.hidden_size : (model.hidden_size * 2)]
    scalar_slice = seq[:, :, -2:]
    cell_usage = diagnostics["cell_usage"]
    usage_probs = cell_usage / cell_usage.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
    usage_entropy = -(usage_probs * usage_probs.clamp_min(1.0e-6).log()).sum(dim=-1).mean()
    return {
        "event_rate": float(output["event_rate"].item()),
        "active_fraction": float(output["active_fraction"].item()),
        "coherence": float(output["coherence"].item()),
        "router_sparsity": float(output["router_sparsity"].item()),
        "write_gate_mean": float(diagnostics["write_gate_trace"].mean().item()),
        "write_gate_std": float(diagnostics["write_gate_trace"].std(unbiased=False).item()),
        "phase_match_abs_mean": float(diagnostics["phase_match_trace"].abs().mean().item()),
        "novelty_mean": float(diagnostics["novelty_trace"].mean().item()),
        "memory_surprise_mean": float(diagnostics["memory_surprise_trace"].mean().item()),
        "retention_mean": float(diagnostics["retention_trace"].mean().item()),
        "stale_write_mean": float(diagnostics["stale_write_trace"].mean().item()),
        "read_focus_mean": float(diagnostics["read_focus_trace"].mean().item()),
        "read_focus_max": float(diagnostics["read_focus_trace"].max().item()),
        "role_focus_mean": float(diagnostics["role_focus_trace"].mean().item()),
        "role_focus_max": float(diagnostics["role_focus_trace"].max().item()),
        "role_address_mean": float(diagnostics["role_address_trace"].mean().item()),
        "role_address_abs_mean": float(diagnostics["role_address_trace"].abs().mean().item()),
        "active_cell_fraction_mean": float(diagnostics["active_cell_fraction_trace"].mean().item()),
        "cell_usage_mean": float(cell_usage.mean().item()),
        "cell_usage_max": float(cell_usage.max().item()),
        "cell_usage_entropy": float(usage_entropy.item()),
        "cell_coherence_mean": float(diagnostics["cell_coherence"].mean().item()),
        "cell_coherence_max": float(diagnostics["cell_coherence"].max().item()),
        "memory_slice_abs_mean": float(memory_slice.abs().mean().item()),
        "scalar_slice_abs_mean": float(scalar_slice.abs().mean().item()),
    }


def _evaluate_lm(model: ProbingRHMByteLM, loader: DataLoader, device: str) -> dict[str, float]:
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


def _load_lm_loaders(root: Path, raw_sample_relative_path: str, seq_len: int, max_eval_bytes: int) -> tuple[dict[str, Any], DataLoader, DataLoader]:
    manifest = build_causal_lm_suite(
        root,
        output_dir=root / "diagnostic_causal_lm_data" / Path(raw_sample_relative_path).stem,
        spec=DataSpec(
            seq_len=seq_len,
            train_stride=seq_len,
            eval_stride=seq_len,
            context_dim=4,
            max_eval_bytes=max_eval_bytes,
            raw_sample_relative_path=raw_sample_relative_path,
        ),
    )
    data_root = root / "diagnostic_causal_lm_data" / Path(raw_sample_relative_path).stem
    train_payload = torch.load(data_root / "train.pt", map_location="cpu")
    val_payload = torch.load(data_root / "val.pt", map_location="cpu")
    train_loader = DataLoader(LMBatchDataset(train_payload), batch_size=16, shuffle=True)
    val_loader = DataLoader(LMBatchDataset(val_payload), batch_size=16, shuffle=False)
    return manifest, train_loader, val_loader


@dataclass
class ProbeConfig:
    name: str
    hidden_size: int
    num_entities: int
    num_relation_cells: int
    num_bands: int
    memory_read_scale: float = 1.0


PROBE_CONFIGS = [
    ProbeConfig("full", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=4, memory_read_scale=1.0),
    ProbeConfig("no_memory_read", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=4, memory_read_scale=0.0),
    ProbeConfig("half_memory_read", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=4, memory_read_scale=0.5),
    ProbeConfig("boosted_memory_read", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=4, memory_read_scale=1.5),
    ProbeConfig("few_cells", hidden_size=48, num_entities=12, num_relation_cells=8, num_bands=4, memory_read_scale=1.0),
    ProbeConfig("more_cells", hidden_size=48, num_entities=12, num_relation_cells=24, num_bands=4, memory_read_scale=1.0),
    ProbeConfig("few_bands", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=2, memory_read_scale=1.0),
    ProbeConfig("more_bands", hidden_size=48, num_entities=12, num_relation_cells=16, num_bands=6, memory_read_scale=1.0),
    ProbeConfig("smaller_hidden", hidden_size=32, num_entities=10, num_relation_cells=12, num_bands=4, memory_read_scale=1.0),
]

PROBE_CONFIG_INDEX = {config.name: config for config in PROBE_CONFIGS}


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressTracker:
    def __init__(self, *, total_steps: int, output_dir: Path) -> None:
        self.total_steps = max(1, int(total_steps))
        self.output_dir = output_dir
        self.started = time.perf_counter()
        self.completed = 0

    def begin(self, label: str) -> None:
        elapsed = time.perf_counter() - self.started
        remaining = self.total_steps - self.completed
        rough_eta = remaining * 65.0
        print(
            f"[{self.completed:02d}/{self.total_steps:02d}] starting {label} | elapsed={_format_duration(elapsed)} | rough_eta={_format_duration(rough_eta)}",
            flush=True,
        )

    def finish(self, label: str) -> None:
        self.completed += 1
        elapsed = time.perf_counter() - self.started
        avg = elapsed / max(self.completed, 1)
        remaining = max(0, self.total_steps - self.completed)
        eta = avg * remaining
        filled = int(round((self.completed / self.total_steps) * 24))
        bar = "#" * filled + "-" * (24 - filled)
        payload = {
            "completed": self.completed,
            "total": self.total_steps,
            "label": label,
            "elapsed_sec": elapsed,
            "eta_sec": eta,
        }
        (self.output_dir / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[{bar}] {self.completed}/{self.total_steps} done | last={label} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
            flush=True,
        )


def run_lm_probe(
    *,
    root: Path,
    raw_sample_relative_path: str,
    config: ProbeConfig,
    device: str,
    max_updates: int,
    eval_interval: int,
) -> dict[str, Any]:
    set_seed(0)
    manifest, train_loader, val_loader = _load_lm_loaders(root, raw_sample_relative_path, seq_len=96, max_eval_bytes=65536)
    model = ProbingRHMByteLM(
        vocab_size=int(manifest["vocab_size"]),
        max_seq_len=96,
        embed_dim=64,
        context_dim=4,
        hidden_size=config.hidden_size,
        num_entities=config.num_entities,
        num_relation_cells=config.num_relation_cells,
        num_bands=config.num_bands,
        memory_read_scale=config.memory_read_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_iter = iter(train_loader)
    curve: list[dict[str, Any]] = []
    grad_norms: list[float] = []
    start = time.perf_counter()

    initial_eval = _evaluate_lm(model, val_loader, device)
    initial_diag = _diagnostic_snapshot(model, val_loader, device)
    curve.append({"step": 0, **initial_eval, **{f"diag_{k}": v for k, v in initial_diag.items()}})

    for step in range(1, max_updates + 1):
        try:
            input_ids, target_ids, loss_mask, context = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, target_ids, loss_mask, context = next(train_iter)
        del context
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(input_ids.to(device), None)
        loss, _ = _masked_next_token_loss(output["logits"], target_ids.to(device), loss_mask.to(device))
        reg = 0.0003 * output["active_fraction"]
        total = loss + reg
        total.backward()
        grad_norms.append(_global_grad_norm(list(model.parameters())))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_interval == 0 or step == max_updates:
            val_metrics = _evaluate_lm(model, val_loader, device)
            diag = _diagnostic_snapshot(model, val_loader, device)
            curve.append(
                {
                    "step": step,
                    "train_loss": float(loss.item()),
                    "grad_norm": float(sum(grad_norms[-eval_interval:]) / max(1, min(eval_interval, len(grad_norms)))),
                    **val_metrics,
                    **{f"diag_{k}": v for k, v in diag.items()},
                }
            )

    runtime_sec = time.perf_counter() - start
    final = curve[-1]
    return {
        "config": config.name,
        "raw_sample_relative_path": raw_sample_relative_path,
        "params": sum(p.numel() for p in model.parameters()),
        "runtime_sec": runtime_sec,
        "best_val_loss": min(float(row["loss"]) for row in curve),
        "final_val_loss": float(final["loss"]),
        "final_token_accuracy": float(final["token_accuracy"]),
        "curve": curve,
    }


def _evaluate_native(model: ResonantHypergraphMemoryModel, loader: DataLoader, device: str, memory_read_scale: float) -> dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    coherence = 0.0
    active_fraction = 0.0
    with torch.no_grad():
        for x, context, y in loader:
            output = model(x.to(device), context.to(device), memory_read_scale=memory_read_scale)
            logits = output["logits"].reshape(-1)
            loss = criterion(logits, y.to(device))
            preds = (torch.sigmoid(logits) >= 0.5).float()
            total_loss += float(loss.item()) * int(y.numel())
            total_correct += int((preds.cpu() == y).sum().item())
            total_count += int(y.numel())
            coherence += float(output["coherence"].item())
            active_fraction += float(output["active_fraction"].item())
    batches = max(len(loader), 1)
    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": total_correct / max(total_count, 1),
        "coherence": coherence / batches,
        "active_fraction": active_fraction / batches,
    }


def run_native_probe(task: str, config: ProbeConfig, device: str, epochs: int = 4) -> dict[str, Any]:
    set_seed(0)
    if task == "async_bind":
        generator = generate_async_binding_data
        input_size, context_size, seq_len = 12, 4, 48
    elif task == "role_completion":
        generator = generate_role_completion_data
        input_size, context_size, seq_len = 18, 18, 20
    else:
        raise KeyError(task)

    def make_loader(count: int, seed: int, batch_size: int) -> DataLoader:
        set_seed(seed)
        x, context, y = generator(count, seq_len=seq_len, input_size=input_size, context_size=context_size, device="cpu")
        return DataLoader(TensorDataset(x, context, y), batch_size=batch_size, shuffle=True)

    train_loader = make_loader(256, 0, 32)
    val_loader = make_loader(96, 1, 64)
    model = ResonantHypergraphMemoryModel(
        input_size=input_size,
        context_size=context_size,
        hidden_size=config.hidden_size,
        num_entities=config.num_entities,
        num_relation_cells=config.num_relation_cells,
        num_bands=config.num_bands,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.BCEWithLogitsLoss()
    curve: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        grad_norms: list[float] = []
        for x, context, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(x.to(device), context.to(device), memory_read_scale=config.memory_read_scale, return_diagnostics=True)
            loss = criterion(output["logits"].reshape(-1), y.to(device))
            loss.backward()
            grad_norms.append(_global_grad_norm(list(model.parameters())))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        metrics = _evaluate_native(model, val_loader, device, config.memory_read_scale)
        curve.append(
            {
                "epoch": epoch,
                "grad_norm": sum(grad_norms) / max(len(grad_norms), 1),
                **metrics,
            }
        )

    final = curve[-1]
    return {
        "task": task,
        "config": config.name,
        "params": sum(p.numel() for p in model.parameters()),
        "final_val_loss": final["loss"],
        "final_val_accuracy": final["accuracy"],
        "curve": curve,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\rhm_relation_memory\\diagnostics")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--profile", choices=["quick", "standard", "full"], default="standard")
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.profile == "quick":
        domain_corpora = ["fineweb_edu", "tinystories"]
        fineweb_configs = ["full", "no_memory_read", "few_cells", "few_bands"]
        native_config_names = ["full", "no_memory_read", "few_cells"]
        domain_updates, domain_eval_interval = 6, 3
        ablation_updates, ablation_eval_interval = 10, 5
        native_epochs = 2
        expected_runtime = "about 6-12 minutes"
    elif args.profile == "full":
        domain_corpora = list(CORPUS_FILES.keys())
        fineweb_configs = [config.name for config in PROBE_CONFIGS]
        native_config_names = ["full", "no_memory_read", "few_cells", "few_bands", "more_bands"]
        domain_updates, domain_eval_interval = 16, 4
        ablation_updates, ablation_eval_interval = 24, 6
        native_epochs = 5
        expected_runtime = "about 30-50 minutes"
    else:
        domain_corpora = list(CORPUS_FILES.keys())
        fineweb_configs = [config.name for config in PROBE_CONFIGS]
        native_config_names = ["full", "no_memory_read", "few_cells", "few_bands", "more_bands"]
        domain_updates, domain_eval_interval = 12, 4
        ablation_updates, ablation_eval_interval = 20, 5
        native_epochs = 4
        expected_runtime = "about 20-30 minutes"

    selected_fineweb_configs = [PROBE_CONFIG_INDEX[name] for name in fineweb_configs]
    native_configs = [PROBE_CONFIG_INDEX[name] for name in native_config_names]
    total_steps = len(domain_corpora) + len(selected_fineweb_configs) + (2 * len(native_configs))
    tracker = ProgressTracker(total_steps=total_steps, output_dir=output_dir)
    print(
        f"Planned diagnostic steps: {total_steps} total "
        f"({len(domain_corpora)} domain probes, {len(selected_fineweb_configs)} FineWeb ablations, {2 * len(native_configs)} native-task ablations).",
        flush=True,
    )
    print(f"Expected runtime on this GPU is {expected_runtime}.", flush=True)

    domain_rows: list[dict[str, Any]] = []
    for corpus in domain_corpora:
        raw_path = CORPUS_FILES[corpus]
        tracker.begin(f"domain:{corpus}")
        result = run_lm_probe(
            root=root,
            raw_sample_relative_path=raw_path,
            config=PROBE_CONFIG_INDEX["full"],
            device=args.device,
            max_updates=domain_updates,
            eval_interval=domain_eval_interval,
        )
        domain_rows.append(
            {
                "corpus": corpus,
                "best_val_loss": result["best_val_loss"],
                "final_val_loss": result["final_val_loss"],
                "final_token_accuracy": result["final_token_accuracy"],
                "params": result["params"],
                "runtime_sec": result["runtime_sec"],
            }
        )
        tracker.finish(f"domain:{corpus}")

    ablation_rows: list[dict[str, Any]] = []
    ablation_curves: dict[str, Any] = {}
    for config in selected_fineweb_configs:
        tracker.begin(f"fineweb_ablation:{config.name}")
        result = run_lm_probe(
            root=root,
            raw_sample_relative_path=CORPUS_FILES["fineweb_edu"],
            config=config,
            device=args.device,
            max_updates=ablation_updates,
            eval_interval=ablation_eval_interval,
        )
        ablation_curves[config.name] = result["curve"]
        ablation_rows.append(
            {
                "config": config.name,
                "params": result["params"],
                "best_val_loss": result["best_val_loss"],
                "final_val_loss": result["final_val_loss"],
                "final_token_accuracy": result["final_token_accuracy"],
                "runtime_sec": result["runtime_sec"],
            }
        )
        tracker.finish(f"fineweb_ablation:{config.name}")

    native_rows: list[dict[str, Any]] = []
    native_curves: dict[str, Any] = {}
    for task in ("async_bind", "role_completion"):
        for config in native_configs:
            tracker.begin(f"native:{task}:{config.name}")
            result = run_native_probe(task, config, args.device, epochs=native_epochs)
            native_curves[f"{task}:{config.name}"] = result["curve"]
            native_rows.append(
                {
                    "task": task,
                    "config": config.name,
                    "params": result["params"],
                    "final_val_loss": result["final_val_loss"],
                    "final_val_accuracy": result["final_val_accuracy"],
                }
            )
            tracker.finish(f"native:{task}:{config.name}")

    summary = {
        "domain_fit": domain_rows,
        "fineweb_ablation": ablation_rows,
        "native_ablation": native_rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "ablation_curves.json").write_text(json.dumps(ablation_curves, indent=2), encoding="utf-8")
    (output_dir / "native_curves.json").write_text(json.dumps(native_curves, indent=2), encoding="utf-8")
    _write_csv(output_dir / "domain_fit.csv", domain_rows)
    _write_csv(output_dir / "fineweb_ablation.csv", ablation_rows)
    _write_csv(output_dir / "native_ablation.csv", native_rows)


if __name__ == "__main__":
    main()
