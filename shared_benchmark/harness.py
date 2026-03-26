from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

try:
    from .locked_context_phase_benchmark import DEFAULT_SPEC
except ImportError:
    from locked_context_phase_benchmark import DEFAULT_SPEC


DEFAULT_BENCHMARK_ROOT = Path(__file__).resolve().parent
SCALAR_AUX_KEYS = (
    "event_rate",
    "active_fraction",
    "mask_sparsity",
    "effective_weight_sparsity",
)


@dataclass(frozen=True)
class LockedBatch:
    x: Tensor
    context: Tensor
    y: Tensor

    def to(self, device: str | torch.device) -> "LockedBatch":
        return LockedBatch(
            x=self.x.to(device),
            context=self.context.to(device),
            y=self.y.to(device),
        )


@dataclass
class BenchmarkRunSummary:
    benchmark_name: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    runtime_sec: float
    manifest_sha256: str
    split_sha256: dict[str, str]
    aux_metrics: dict[str, float]
    config: dict[str, Any]


@dataclass(frozen=True)
class BenchmarkRunConfig:
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT
    output_dir: Path | None = None
    seed: int = 0
    device: str = "cpu"
    epochs: int = 3
    train_batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.0
    grad_clip_norm: float | None = 1.0
    selection_metric: str = "val_accuracy"
    max_train_batches: int | None = None
    max_eval_batches: int | None = None
    num_workers: int = 0


class LockedTensorDataset(Dataset[LockedBatch]):
    def __init__(self, payload: Mapping[str, Tensor]) -> None:
        self.x = payload["x"].cpu()
        self.context = payload["context"].cpu()
        self.y = payload["y"].cpu()

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int) -> LockedBatch:
        return LockedBatch(
            x=self.x[index],
            context=self.context[index],
            y=self.y[index],
        )


ForwardFn = Callable[[nn.Module, LockedBatch], Tensor | Mapping[str, Any]]
RegularizerFn = Callable[[Tensor | Mapping[str, Any]], Tensor | float]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_split_path(benchmark_root: Path, split_path: str) -> Path:
    path = Path(split_path)
    if not path.is_absolute():
        path = benchmark_root / path
    return path


def load_manifest(benchmark_root: Path = DEFAULT_BENCHMARK_ROOT) -> dict[str, Any]:
    manifest_path = Path(benchmark_root) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Locked benchmark manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_locked_artifacts(
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    required_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, Any]:
    benchmark_root = Path(benchmark_root)
    manifest_path = benchmark_root / "manifest.json"
    manifest = load_manifest(benchmark_root)
    split_info = manifest.get("splits", {})

    missing = [name for name in required_splits if name not in split_info]
    if missing:
        raise ValueError(f"Locked benchmark manifest is missing required splits: {missing}")

    verified_splits: dict[str, Any] = {}
    for split_name in required_splits:
        entry = split_info[split_name]
        split_path = _resolve_split_path(benchmark_root, entry["path"])
        if not split_path.exists():
            raise FileNotFoundError(f"Locked split missing on disk: {split_path}")
        observed_sha = _file_sha256(split_path)
        expected_sha = entry["sha256"]
        if observed_sha != expected_sha:
            raise ValueError(
                f"Locked split checksum mismatch for {split_name}: "
                f"expected {expected_sha}, got {observed_sha}"
            )
        verified_splits[split_name] = {
            "path": str(split_path),
            "sha256": observed_sha,
            "size": int(entry["size"]),
            "seed": int(entry.get("seed", -1)),
        }

    return {
        "benchmark_name": manifest["spec"]["name"],
        "manifest_sha256": _file_sha256(manifest_path),
        "spec": manifest["spec"],
        "leak_policy": manifest.get("leak_policy", {}),
        "splits": verified_splits,
    }


def load_locked_payload(
    split_name: str,
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    device: str = "cpu",
    verify: bool = True,
) -> dict[str, Tensor]:
    benchmark_root = Path(benchmark_root)
    manifest = verify_locked_artifacts(benchmark_root) if verify else load_manifest(benchmark_root)
    split_entry = manifest["splits"][split_name]
    split_path = _resolve_split_path(benchmark_root, split_entry["path"])
    payload = torch.load(split_path, map_location=device)
    return {
        "x": payload["x"].to(device),
        "context": payload["context"].to(device),
        "y": payload["y"].to(device),
    }


def _collate_locked_batch(samples: list[LockedBatch]) -> LockedBatch:
    return LockedBatch(
        x=torch.stack([sample.x for sample in samples], dim=0),
        context=torch.stack([sample.context for sample in samples], dim=0),
        y=torch.stack([sample.y for sample in samples], dim=0),
    )


def build_locked_dataloader(
    split_name: str,
    *,
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    batch_size: int = 32,
    shuffle: bool | None = None,
    verify: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    payload = load_locked_payload(split_name=split_name, benchmark_root=benchmark_root, device="cpu", verify=verify)
    dataset = LockedTensorDataset(payload)
    if shuffle is None:
        shuffle = split_name == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate_locked_batch,
    )


def build_locked_dataloaders(
    *,
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    verify: bool = True,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    return {
        "train": build_locked_dataloader(
            "train",
            benchmark_root=benchmark_root,
            batch_size=train_batch_size,
            shuffle=True,
            verify=verify,
            num_workers=num_workers,
        ),
        "val": build_locked_dataloader(
            "val",
            benchmark_root=benchmark_root,
            batch_size=eval_batch_size,
            shuffle=False,
            verify=verify,
            num_workers=num_workers,
        ),
        "test": build_locked_dataloader(
            "test",
            benchmark_root=benchmark_root,
            batch_size=eval_batch_size,
            shuffle=False,
            verify=verify,
            num_workers=num_workers,
        ),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def default_forward(model: nn.Module, batch: LockedBatch) -> Tensor | Mapping[str, Any]:
    return model(batch.x, batch.context)


def _scalarize(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu().item())
    if isinstance(value, (float, int)):
        return float(value)
    return None


def _unpack_model_output(output: Tensor | Mapping[str, Any]) -> tuple[Tensor, dict[str, float]]:
    if isinstance(output, Tensor):
        return output.reshape(-1), {}

    if "logits" in output:
        logits = output["logits"]
    elif "predictions" in output:
        logits = output["predictions"]
    else:
        raise KeyError("Model output must provide either 'logits' or 'predictions'.")

    aux: dict[str, float] = {}
    for key in SCALAR_AUX_KEYS:
        scalar = _scalarize(output.get(key))
        if scalar is not None:
            aux[key] = scalar
    return logits.reshape(-1), aux


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def evaluate_binary_model(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str,
    forward_fn: ForwardFn = default_forward,
    max_batches: int | None = None,
) -> dict[str, Any]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_examples = 0
    total_loss = 0.0
    total_correct = 0.0
    total_true_positive = 0.0
    total_true_negative = 0.0
    total_false_positive = 0.0
    total_false_negative = 0.0
    aux_totals: dict[str, float] = {}

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = batch.to(device)
            output = forward_fn(model, batch)
            logits, aux = _unpack_model_output(output)
            targets = batch.y.reshape_as(logits)
            loss = criterion(logits, targets)
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            batch_size = int(targets.shape[0])
            true_positive = float(((predictions == 1.0) & (targets == 1.0)).float().sum().item())
            true_negative = float(((predictions == 0.0) & (targets == 0.0)).float().sum().item())
            false_positive = float(((predictions == 1.0) & (targets == 0.0)).float().sum().item())
            false_negative = float(((predictions == 0.0) & (targets == 1.0)).float().sum().item())

            total_examples += batch_size
            total_loss += float(loss.item()) * batch_size
            total_correct += float((predictions == targets).float().sum().item())
            total_true_positive += true_positive
            total_true_negative += true_negative
            total_false_positive += false_positive
            total_false_negative += false_negative
            for key, value in aux.items():
                aux_totals[key] = aux_totals.get(key, 0.0) + (value * batch_size)

    if total_examples == 0:
        raise ValueError("Evaluation loader produced zero examples.")

    precision = total_true_positive / max(1.0, total_true_positive + total_false_positive)
    recall = total_true_positive / max(1.0, total_true_positive + total_false_negative)
    specificity = total_true_negative / max(1.0, total_true_negative + total_false_positive)
    balanced_accuracy = 0.5 * (recall + specificity)
    f1 = 0.0 if (precision + recall) == 0.0 else (2.0 * precision * recall) / (precision + recall)
    positive_rate = (total_true_positive + total_false_positive) / max(1.0, total_examples)
    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "positive_rate": positive_rate,
    }
    for key, total in aux_totals.items():
        metrics[key] = total / total_examples
    return metrics


def run_binary_benchmark(
    model: nn.Module,
    *,
    config: BenchmarkRunConfig | None = None,
    forward_fn: ForwardFn = default_forward,
    regularizer_fn: RegularizerFn | None = None,
    optimizer_factory: Callable[[Any], torch.optim.Optimizer] | None = None,
) -> BenchmarkRunSummary:
    config = config or BenchmarkRunConfig()
    _set_seed(config.seed)
    manifest = verify_locked_artifacts(config.benchmark_root)
    loaders = build_locked_dataloaders(
        benchmark_root=config.benchmark_root,
        train_batch_size=config.train_batch_size,
        eval_batch_size=config.eval_batch_size,
        verify=False,
        num_workers=config.num_workers,
    )

    model = model.to(config.device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optimizer_factory(model.parameters()) if optimizer_factory else torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    best_val_metrics: dict[str, Any] | None = None
    selection_key = config.selection_metric[4:] if config.selection_metric.startswith("val_") else config.selection_metric
    maximize = selection_key != "loss"
    best_score = float("-inf") if maximize else float("inf")
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch_index, batch in enumerate(loaders["train"]):
            if config.max_train_batches is not None and batch_index >= config.max_train_batches:
                break
            batch = batch.to(config.device)
            optimizer.zero_grad(set_to_none=True)
            output = forward_fn(model, batch)
            logits, _ = _unpack_model_output(output)
            targets = batch.y.reshape_as(logits)
            loss = criterion(logits, targets)
            if regularizer_fn is not None:
                regularizer_value = regularizer_fn(output)
                if not isinstance(regularizer_value, Tensor):
                    regularizer_value = torch.tensor(float(regularizer_value), device=config.device)
                loss = loss + regularizer_value
            loss.backward()
            if config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
            optimizer.step()

        val_metrics = evaluate_binary_model(
            model,
            loaders["val"],
            device=config.device,
            forward_fn=forward_fn,
            max_batches=config.max_eval_batches,
        )
        if selection_key not in val_metrics:
            raise KeyError(f"Selection metric '{config.selection_metric}' resolved to missing key '{selection_key}'.")
        score = float(val_metrics[selection_key])
        is_better = score > best_score if maximize else score < best_score
        if best_state is None or is_better:
            best_epoch = epoch
            best_score = score
            best_val_metrics = val_metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None or best_val_metrics is None:
        raise RuntimeError("Training completed without producing a best checkpoint.")

    model.load_state_dict(best_state)
    test_metrics = evaluate_binary_model(
        model,
        loaders["test"],
        device=config.device,
        forward_fn=forward_fn,
        max_batches=config.max_eval_batches,
    )

    aux_metrics = {
        key: float(value)
        for key, value in test_metrics.items()
        if key not in {"loss", "accuracy"}
    }
    summary = BenchmarkRunSummary(
        benchmark_name=str(manifest["benchmark_name"]),
        seed=config.seed,
        params=count_parameters(model),
        best_epoch=best_epoch,
        val_loss=float(best_val_metrics["loss"]),
        val_accuracy=float(best_val_metrics["accuracy"]),
        test_loss=float(test_metrics["loss"]),
        test_accuracy=float(test_metrics["accuracy"]),
        runtime_sec=time.perf_counter() - started,
        manifest_sha256=str(manifest["manifest_sha256"]),
        split_sha256={name: entry["sha256"] for name, entry in manifest["splits"].items()},
        aux_metrics=aux_metrics,
        config={
            "epochs": config.epochs,
            "train_batch_size": config.train_batch_size,
            "eval_batch_size": config.eval_batch_size,
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "selection_metric": config.selection_metric,
            "max_train_batches": config.max_train_batches,
            "max_eval_batches": config.max_eval_batches,
            "device": config.device,
        },
    )

    if config.output_dir is not None:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"locked_context_phase_seed{config.seed}.json"
        out_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    return summary
