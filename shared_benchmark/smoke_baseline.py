from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

try:
    from .harness import BenchmarkRunConfig, run_binary_benchmark
    from .locked_context_phase_benchmark import DEFAULT_SPEC
except ImportError:
    from harness import BenchmarkRunConfig, run_binary_benchmark
    from locked_context_phase_benchmark import DEFAULT_SPEC


class TinyLockedBaseline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        feature_dim = (DEFAULT_SPEC.seq_len * DEFAULT_SPEC.input_dim) + DEFAULT_SPEC.context_dim
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> dict[str, torch.Tensor]:
        features = torch.cat([x.reshape(x.shape[0], -1), context], dim=-1)
        logits = self.net(features).squeeze(-1)
        active_fraction = (x[:, :, :2].abs() > 0.05).float().mean()
        return {
            "logits": logits,
            "active_fraction": active_fraction,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\shared_benchmark\\smoke_out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-train-batches", type=int, default=1)
    parser.add_argument("--max-eval-batches", type=int, default=1)
    args = parser.parse_args()

    summary = run_binary_benchmark(
        TinyLockedBaseline(),
        config=BenchmarkRunConfig(
            benchmark_root=Path(args.benchmark_root),
            output_dir=Path(args.output_dir),
            seed=args.seed,
            device=args.device,
            epochs=args.epochs,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
        ),
    )
    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()

