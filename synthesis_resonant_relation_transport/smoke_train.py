from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT.parent))

from synthesis_resonant_relation_transport.toy_lm import train_and_evaluate_variant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--train-samples", type=int, default=256)
    parser.add_argument("--val-samples", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "smoke_results.json"))
    args = parser.parse_args()

    variants = ["full", "no_memory", "no_resonance", "no_homeostasis"]
    results = [
        train_and_evaluate_variant(
            variant=name,
            steps=args.steps,
            train_samples=args.train_samples,
            val_samples=args.val_samples,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
        )
        for name in variants
    ]
    payload = {
        "steps": args.steps,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "results": results,
    }
    output_path = Path(args.output)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
