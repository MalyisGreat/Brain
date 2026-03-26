from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rhm_relation_memory_variant_lab.run_variant_sweep import run_lm_probe, run_native_probe


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Research sweep for five RHM architecture directions.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "fineweb_benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rhm_relation_memory_variant_lab" / "research_results",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lm-updates", type=int, default=8)
    parser.add_argument("--native-epochs", type=int, default=2)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "surprise_role_gate_microcells_stride3_lazyentities",
            "research_act_halting",
            "research_retentive_chunk",
            "research_fast_assoc",
            "research_hopfield_refine",
            "research_multiscale_slow",
        ],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_steps = len(args.models) * 3
    started = time.perf_counter()
    completed = 0
    results: dict[str, Any] = {"models": []}

    print(
        f"Planned research sweep: {len(args.models)} models, {total_steps} stages, expected runtime roughly {_format_duration(total_steps * max(args.lm_updates, 1) * 8)} to {_format_duration(total_steps * max(args.lm_updates, 1) * 14)}.",
        flush=True,
    )

    for model_name in args.models:
        row: dict[str, Any] = {"model": model_name}
        for stage in ("lm", "async_bind", "role_completion"):
            elapsed = time.perf_counter() - started
            avg = elapsed / completed if completed else 55.0
            eta = avg * (total_steps - completed)
            print(
                f"[{completed:02d}/{total_steps:02d}] starting {model_name}:{stage} | elapsed={_format_duration(elapsed)} | eta={_format_duration(eta)}",
                flush=True,
            )
            if stage == "lm":
                row["lm"] = run_lm_probe(
                    root=args.root,
                    model_name=model_name,
                    device=args.device,
                    max_updates=args.lm_updates,
                    eval_interval=max(1, args.lm_updates // 2),
                )
            else:
                row[stage] = run_native_probe(
                    model_name=model_name,
                    task=stage,
                    device=args.device,
                    epochs=args.native_epochs,
                )
            completed += 1
            (args.output_dir / "progress.json").write_text(
                json.dumps(
                    {
                        "completed": completed,
                        "total": total_steps,
                        "last": f"{model_name}:{stage}",
                        "elapsed_sec": time.perf_counter() - started,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        results["models"].append(row)

    baseline = next(row for row in results["models"] if row["model"] == args.models[0])
    for row in results["models"]:
        row["delta_vs_current_best"] = {
            "lm_loss": row["lm"]["best_val_loss"] - baseline["lm"]["best_val_loss"],
            "async_bind": row["async_bind"]["best_val_loss"] - baseline["async_bind"]["best_val_loss"],
            "role_completion": row["role_completion"]["best_val_loss"] - baseline["role_completion"]["best_val_loss"],
        }
        row["overall_score"] = (
            row["lm"]["best_val_loss"]
            + (0.25 * row["async_bind"]["best_val_loss"])
            + (0.25 * row["role_completion"]["best_val_loss"])
        )

    results["models"].sort(key=lambda row: row["overall_score"])
    results["elapsed_sec"] = time.perf_counter() - started
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
