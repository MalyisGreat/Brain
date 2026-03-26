from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class LockedBenchmarkSpec:
    name: str = "locked_context_phase_window_v1"
    seq_len: int = 64
    input_dim: int = 4
    context_dim: int = 3
    slow_period: int = 32
    preferred_interval: int = 4
    wrong_intervals: tuple[int, int, int] = (2, 7, 9)
    phase_width: float = 0.42
    good_amplitude: float = 0.62
    bad_amplitudes: tuple[float, float] = (0.25, 1.20)
    noise_std: float = 0.035
    train_seed: int = 31415
    val_seed: int = 27182
    test_seed: int = 16180
    train_size: int = 512
    val_size: int = 128
    test_size: int = 128


DEFAULT_SPEC = LockedBenchmarkSpec()


def _torch_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_starts(mask: Tensor, interval: int) -> list[int]:
    starts: list[int] = []
    seq_len = int(mask.shape[0])
    for step in range(seq_len - interval):
        if bool(mask[step]) and bool(mask[step + interval]):
            starts.append(step)
    return starts


def generate_locked_split(
    n_samples: int,
    seed: int,
    spec: LockedBenchmarkSpec = DEFAULT_SPEC,
    device: str = "cpu",
) -> dict[str, Tensor]:
    """
    Shared benchmark for all moonshot neurons.

    Inputs:
    - channel 0: pulse family A
    - channel 1: pulse family B
    - channel 2: slow sin phase
    - channel 3: slow cos phase
    - context: one-hot target family (2 dims) + preferred/anti phase selector (1 dim)

    Positive label:
    - targeted family uses the preferred interval
    - targeted family amplitude sits in the Goldilocks range
    - targeted family pulse pair lands in the context-selected phase window

    Negative label:
    - exactly one of the three target conditions is violated
    - distractor family may partially satisfy a different subset, so context matters
    """
    rng = random.Random(seed)
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(seed)

    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    t_axis = torch.arange(spec.seq_len, dtype=torch.float32)
    phase_threshold = math.cos(spec.phase_width)

    for idx in range(n_samples):
        target_family = rng.randrange(2)
        target_preferred_window = rng.choice([0, 1])  # 0 preferred, 1 anti
        label = float(rng.choice([0, 1]))

        context[idx, target_family] = 1.0
        context[idx, 2] = float(target_preferred_window)
        y[idx] = label

        phase_offset = rng.random() * 2.0 * math.pi
        slow_phase = (2.0 * math.pi * t_axis / float(spec.slow_period)) + phase_offset
        x[idx, :, 2] = torch.sin(slow_phase)
        x[idx, :, 3] = torch.cos(slow_phase)
        preferred_mask = x[idx, :, 3] > phase_threshold
        anti_mask = x[idx, :, 3] < -phase_threshold

        good_phase_mask = preferred_mask if target_preferred_window == 0 else anti_mask
        bad_phase_mask = anti_mask if target_preferred_window == 0 else preferred_mask

        if label > 0.5:
            interval = spec.preferred_interval
            amplitude = spec.good_amplitude
            phase_mask = good_phase_mask
        else:
            violation = rng.choice(["interval", "amplitude", "phase"])
            interval = spec.preferred_interval if violation != "interval" else rng.choice(list(spec.wrong_intervals))
            amplitude = spec.good_amplitude if violation != "amplitude" else rng.choice(list(spec.bad_amplitudes))
            phase_mask = good_phase_mask if violation != "phase" else bad_phase_mask

        starts = _valid_starts(phase_mask, interval)
        if not starts:
            starts = _valid_starts(preferred_mask | anti_mask, interval)
        if not starts:
            starts = [spec.seq_len // 4]

        start = rng.choice(starts)
        x[idx, start, target_family] += amplitude
        x[idx, min(spec.seq_len - 1, start + interval), target_family] += amplitude

        distractor_family = 1 - target_family
        distractor_interval = rng.choice([spec.preferred_interval, *spec.wrong_intervals])
        distractor_amplitude = rng.choice([spec.good_amplitude, *spec.bad_amplitudes])
        distractor_phase_mask = rng.choice([preferred_mask, anti_mask])
        distractor_starts = _valid_starts(distractor_phase_mask, distractor_interval)
        if distractor_starts:
            d_start = rng.choice(distractor_starts)
            x[idx, d_start, distractor_family] += distractor_amplitude
            x[idx, min(spec.seq_len - 1, d_start + distractor_interval), distractor_family] += distractor_amplitude

        if rng.random() < 0.5:
            decoy_step = rng.randrange(spec.seq_len)
            decoy_channel = rng.randrange(2)
            x[idx, decoy_step, decoy_channel] += rng.uniform(0.15, 0.40)

        x[idx] += spec.noise_std * torch.randn(spec.seq_len, spec.input_dim, generator=torch_gen)

    return {
        "x": x.to(device),
        "context": context.to(device),
        "y": y.to(device),
    }


def prepare_splits(
    output_dir: Path,
    spec: LockedBenchmarkSpec = DEFAULT_SPEC,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_specs = {
        "train": (spec.train_size, spec.train_seed),
        "val": (spec.val_size, spec.val_seed),
        "test": (spec.test_size, spec.test_seed),
    }
    manifest: dict[str, Any] = {
        "spec": asdict(spec),
        "splits": {},
        "leak_policy": {
            "train_seed": spec.train_seed,
            "val_seed": spec.val_seed,
            "test_seed": spec.test_seed,
            "rule": "Architectures may train only on train split; val/test are fixed held-out artifacts.",
        },
    }

    for split_name, (size, seed) in split_specs.items():
        payload = generate_locked_split(n_samples=size, seed=seed, spec=spec, device="cpu")
        split_path = splits_dir / f"{split_name}.pt"
        torch.save(payload, split_path)
        manifest["splits"][split_name] = {
            "path": str(split_path),
            "sha256": _torch_sha256(split_path),
            "size": size,
            "seed": seed,
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_split(output_dir: Path, split_name: str, device: str = "cpu") -> dict[str, Tensor]:
    payload = torch.load(output_dir / "splits" / f"{split_name}.pt", map_location=device)
    return {
        "x": payload["x"].to(device),
        "context": payload["context"].to(device),
        "y": payload["y"].to(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\shared_benchmark")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.prepare:
        manifest = prepare_splits(output_dir=output_dir)
        print(json.dumps(manifest, indent=2))
    else:
        manifest_path = output_dir / "manifest.json"
        if not manifest_path.exists():
            raise SystemExit("Manifest not found. Run with --prepare first.")
        print(manifest_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
