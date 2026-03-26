from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.suite_tasks import get_task_specs


def _load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_family_scores(summary: dict) -> dict[str, dict[str, float]]:
    specs = get_task_specs()
    family_task_names: dict[str, list[str]] = defaultdict(list)
    for task_name in summary["tasks"]:
        family_task_names[specs[task_name].family].append(task_name)

    rows = summary["rows"]
    model_scores: dict[str, dict[str, float]] = defaultdict(dict)
    for family, task_names in family_task_names.items():
        for model_name in summary["models"]:
            relevant = [
                float(row["test_accuracy"])
                for row in rows
                if row["model"] == model_name and row["task"] in task_names
            ]
            if relevant:
                model_scores[model_name][family] = sum(relevant) / len(relevant)
    return dict(model_scores)


def _compute_analysis(summary: dict) -> dict:
    aggregates = {row["model"]: row for row in summary["aggregates"]}
    family_scores = _compute_family_scores(summary)
    baseline = aggregates.get("gru")
    baseline_mean = baseline["mean_test_accuracy"] if baseline is not None else None

    models: list[dict] = []
    for model_name in summary["models"]:
        aggregate = aggregates.get(model_name)
        if aggregate is None:
            continue
        mean_params = max(1.0, float(aggregate["mean_params"]))
        mean_runtime = max(1.0e-6, float(aggregate["mean_runtime_sec"]))
        models.append(
            {
                "model": model_name,
                "mean_test_accuracy": aggregate["mean_test_accuracy"],
                "mean_rank": aggregate.get("mean_rank"),
                "task_wins": aggregate.get("task_wins", 0),
                "delta_vs_gru": (
                    aggregate["mean_test_accuracy"] - baseline_mean if baseline_mean is not None else None
                ),
                "control_score": family_scores.get(model_name, {}).get("control"),
                "temporal_phase_score": family_scores.get(model_name, {}).get("temporal_phase"),
                "temporal_resonance_score": family_scores.get(model_name, {}).get("temporal_resonance"),
                "multimodal_binding_score": family_scores.get(model_name, {}).get("multimodal_binding"),
                "relational_inverse_score": family_scores.get(model_name, {}).get("relational_inverse"),
                "relational_roles_score": family_scores.get(model_name, {}).get("relational_roles"),
                "accuracy_per_10k_params": aggregate["mean_test_accuracy"] / (mean_params / 10000.0),
                "accuracy_per_runtime_sec": aggregate["mean_test_accuracy"] / mean_runtime,
            }
        )
    models.sort(key=lambda row: row["mean_test_accuracy"], reverse=True)

    return {
        "suite_name": summary["suite_name"],
        "tasks": summary["tasks"],
        "models": models,
        "task_aggregates": summary.get("task_aggregates", []),
    }


def _render_markdown(analysis: dict) -> str:
    lines: list[str] = []
    lines.append(f"# {analysis['suite_name']} Analysis")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Model | Mean Acc | Mean Rank | Task Wins | Delta vs GRU | Control | Temporal | Multimodal | Relational |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in analysis["models"]:
        temporal = row["temporal_phase_score"]
        if row["temporal_resonance_score"] is not None:
            temporal = (
                (temporal or 0.0) + row["temporal_resonance_score"]
            ) / (2 if temporal is not None else 1)
        relational_scores = [score for key, score in row.items() if key in ("relational_inverse_score", "relational_roles_score") and score is not None]
        relational = sum(relational_scores) / len(relational_scores) if relational_scores else None
        lines.append(
            "| {model} | {mean:.4f} | {rank:.2f} | {wins} | {delta:.4f} | {control:.4f} | {temporal:.4f} | {multi:.4f} | {rel:.4f} |".format(
                model=row["model"],
                mean=row["mean_test_accuracy"],
                rank=float(row["mean_rank"] or 0.0),
                wins=row["task_wins"],
                delta=float(row["delta_vs_gru"] or 0.0),
                control=float(row["control_score"] or 0.0),
                temporal=float(temporal or 0.0),
                multi=float(row["multimodal_binding_score"] or 0.0),
                rel=float(relational or 0.0),
            )
        )
    lines.append("")
    lines.append("## Per-Task Winners")
    lines.append("")
    for task in analysis["task_aggregates"]:
        lines.append(f"- `{task['task']}`: `{task['winner']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary)
    analysis = _compute_analysis(_load_summary(summary_path))

    output_json = Path(args.output_json) if args.output_json else summary_path.with_name("analysis.json")
    output_md = Path(args.output_md) if args.output_md else summary_path.with_name("analysis.md")
    output_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    output_md.write_text(_render_markdown(analysis), encoding="utf-8")


if __name__ == "__main__":
    main()
