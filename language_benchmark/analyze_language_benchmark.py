from __future__ import annotations

import argparse
import json
from pathlib import Path


def _render_markdown(summary: dict) -> str:
    lines = ["# Handwritten Language Benchmark", "", "## Overall", ""]
    lines.append("| Model | Group Hit@1 | Group MRR | Mean Acc | Mean Bal Acc | Mean F1 | Mean Runtime | Mean Total Params |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["aggregates"]:
        lines.append(
            f"| {row['model']} | {row['mean_test_group_hit_at_1']:.4f} | {row['mean_test_group_mrr']:.4f} | "
            f"{row['mean_test_accuracy']:.4f} | {row['mean_test_balanced_accuracy']:.4f} | {row['mean_test_f1']:.4f} | "
            f"{row['mean_runtime_sec']:.2f} | {int(row['mean_total_params'])} |"
        )
    lines.extend(["", "## Per-Task Winners", ""])
    for task in summary["task_aggregates"]:
        top = task["rankings"][0]
        lines.append(
            f"- `{task['task']}`: `{task['winner']}` "
            f"(Hit@1={top['mean_test_group_hit_at_1']:.4f}, MRR={top['mean_test_group_mrr']:.4f}, "
            f"Acc={top['mean_test_accuracy']:.4f})"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output_json = Path(args.output_json) if args.output_json else summary_path.with_name("analysis.json")
    output_md = Path(args.output_md) if args.output_md else summary_path.with_name("analysis.md")
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    output_md.write_text(_render_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
