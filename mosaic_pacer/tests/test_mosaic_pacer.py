from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.suite_tasks import DEFAULT_TASK_SPECS
from mosaic_pacer.mosaic_pacer_model import MosaicPacerSequenceModel
from mosaic_pacer.suite_adapter import build_suite_model


def test_model_constructs_with_required_kwargs() -> None:
    model = MosaicPacerSequenceModel(input_size=4, context_size=3)
    assert model.input_size == 4
    assert model.context_size == 3


def test_forward_signature_and_metrics_are_stable() -> None:
    torch.manual_seed(7)
    model = MosaicPacerSequenceModel(
        input_size=4,
        context_size=3,
        hidden_size=24,
        num_lobes=3,
        cells_per_lobe=8,
        workspace_slots=2,
    )
    x = torch.randn(5, 32, 4)
    context = torch.randn(5, 3)
    out = model(x, context)
    assert out["logits"].shape == (5,)
    for key in ("event_rate", "active_fraction", "coherence", "coherence_gate", "coherence_reliability", "router_sparsity"):
        value = float(out[key].item())
        assert 0.0 <= value <= 1.0
    assert torch.isfinite(out["workspace_norm"])


def test_suite_adapter_builds_known_tasks() -> None:
    for spec in DEFAULT_TASK_SPECS:
        model = build_suite_model(spec.name, spec.input_dim, spec.context_dim)
        assert isinstance(model, MosaicPacerSequenceModel)
        x = torch.randn(2, spec.seq_len, spec.input_dim)
        context = torch.randn(2, spec.context_dim)
        out = model(x, context)
        assert out["logits"].shape == (2,)


def test_benchmark_cli_phase_context_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "phase_context_smoke"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--task",
        "phase_context",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--train-batch-size",
        "16",
        "--eval-batch-size",
        "16",
        "--max-train-batches",
        "1",
        "--max-eval-batches",
        "1",
        "--hidden-size",
        "20",
        "--num-lobes",
        "2",
        "--cells-per-lobe",
        "6",
        "--workspace-slots",
        "2",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert summary[0]["task"] == "phase_context_binding_v2"


def test_benchmark_cli_suite_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "suite_smoke"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--task",
        "suite",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--train-batch-size",
        "16",
        "--eval-batch-size",
        "16",
        "--max-train-batches",
        "1",
        "--max-eval-batches",
        "1",
        "--hidden-size",
        "20",
        "--num-lobes",
        "2",
        "--cells-per-lobe",
        "6",
        "--workspace-slots",
        "2",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    suite_summary = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert set(suite_summary["tasks"].keys()) == {spec.name for spec in DEFAULT_TASK_SPECS}
