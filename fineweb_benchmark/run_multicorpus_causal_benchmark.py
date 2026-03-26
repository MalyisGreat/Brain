from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


CORPUS_FILES = {
    "fineweb_edu": "raw/finewebedu_sample-10BT_750k.jsonl",
    "wikitext": "raw/wikitext103_raw_750k.jsonl",
    "tinystories": "raw/tinystories_750k.jsonl",
    "ultrachat": "raw/ultrachat_200k_750k.jsonl",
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
    parser.add_argument("--output-dir", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark\\multicorpus_runs")
    parser.add_argument("--corpora", nargs="+", default=["fineweb_edu", "wikitext", "tinystories", "ultrachat"])
    parser.add_argument("--models", nargs="+", default=["gru", "rhm", "polaris"])
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--width-scale", type=float, default=1.5)
    parser.add_argument("--max-updates", type=int, default=120)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-eval-bytes", type=int, default=131072)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for corpus in args.corpora:
        raw_file = CORPUS_FILES[corpus]
        run_dir = output_dir / corpus
        cmd = [
            sys.executable,
            str(root / "run_causal_lm_benchmark.py"),
            "--root",
            str(root),
            "--output-dir",
            str(run_dir),
            "--models",
            *args.models,
            "--raw-sample-relative-path",
            raw_file,
            "--seq-len",
            str(args.seq_len),
            "--train-stride",
            str(args.seq_len),
            "--eval-stride",
            str(args.seq_len),
            "--max-eval-bytes",
            str(args.max_eval_bytes),
            "--embed-dim",
            str(args.embed_dim),
            "--width-scale",
            str(args.width_scale),
            "--train-batch-size",
            str(args.train_batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--max-updates",
            str(args.max_updates),
            "--eval-interval",
            str(args.eval_interval),
            "--device",
            args.device,
        ]
        subprocess.run(cmd, check=True)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        for row in summary["rows"]:
            rows.append({"corpus": corpus, **row})

    aggregates: list[dict[str, Any]] = []
    for model in args.models:
        model_rows = [row for row in rows if row["model"] == model]
        if not model_rows:
            continue
        aggregates.append(
            {
                "model": model,
                "corpora": sorted({row["corpus"] for row in model_rows}),
                "mean_test_loss": sum(float(row["test_loss"]) for row in model_rows) / len(model_rows),
                "mean_test_token_accuracy": sum(float(row["test_token_accuracy"]) for row in model_rows) / len(model_rows),
                "mean_tokens_per_sec": sum(float(row["tokens_per_sec"]) for row in model_rows) / len(model_rows),
                "mean_params": sum(float(row["params"]) for row in model_rows) / len(model_rows),
            }
        )
    aggregates.sort(key=lambda row: row["mean_test_loss"])

    by_corpus: list[dict[str, Any]] = []
    for corpus in args.corpora:
        corpus_rows = [row for row in rows if row["corpus"] == corpus]
        rankings = sorted(corpus_rows, key=lambda row: float(row["test_loss"]))
        by_corpus.append(
            {
                "corpus": corpus,
                "winner": rankings[0]["model"],
                "rankings": [
                    {
                        "model": row["model"],
                        "test_loss": row["test_loss"],
                        "test_token_accuracy": row["test_token_accuracy"],
                        "tokens_per_sec": row["tokens_per_sec"],
                        "params": row["params"],
                    }
                    for row in rankings
                ],
            }
        )

    summary = {
        "suite_name": "multicorpus_byte_causal_lm_v1",
        "corpora": args.corpora,
        "models": args.models,
        "rows": rows,
        "aggregates": aggregates,
        "by_corpus": by_corpus,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output_dir / "summary.csv", rows)


if __name__ == "__main__":
    main()
