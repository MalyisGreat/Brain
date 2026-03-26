from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pacdr_benchmark import PACDRClassifier
from prdbn_model import PRDBNClassifier, generate_prdbn_sequences
from prdbn_model import PRDBNCell


def _direct_lm_probe_inputs(batch: int = 4, seq_len: int = 64, context_dim: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.randn(batch, seq_len, 4)
    context = torch.zeros(batch, context_dim)
    return x, context


def test_sequence_shapes() -> None:
    x, y = generate_prdbn_sequences(8, seq_len=64)
    assert x.shape == (8, 64, 4)
    assert y.shape == (8,)
    assert torch.all((y == 0.0) | (y == 1.0))


def test_forward_contract() -> None:
    x, _ = generate_prdbn_sequences(4, seq_len=64)
    model = PRDBNClassifier()
    out = model(x)
    assert out["logits"].shape == (4,)
    assert out["tonic"].shape == (4,)
    assert out["burst"].shape == (4,)
    assert 0.0 <= float(out["active_fraction"]) <= 1.0


def test_pacdr_direct_lm_calibration_band() -> None:
    x, context = _direct_lm_probe_inputs()
    model = PACDRClassifier(context_dim=context.shape[-1])
    out = model(x, context=context, return_sequence_features=True)
    assert out["sequence_features"].shape == (4, 64, 9)
    assert 0.05 <= float(out["event_rate"]) <= 0.60
    assert 0.05 <= float(out["active_fraction"]) <= 0.70


def test_pacdr_calibration_ablation_runs_hotter() -> None:
    x, context = _direct_lm_probe_inputs(batch=2, seq_len=32)
    calibrated = PACDRClassifier(context_dim=context.shape[-1])
    ablated = PACDRClassifier(context_dim=context.shape[-1], phase_floor=0.0, homeostasis_gain=0.0)
    calibrated_out = calibrated(x, context=context)
    ablated_out = ablated(x, context=context)
    assert float(calibrated_out["event_rate"]) < float(ablated_out["event_rate"])


def test_prdbn_direct_lm_calibration_band() -> None:
    x, context = _direct_lm_probe_inputs()
    cell = PRDBNCell(context_dim=context.shape[-1])
    out = cell(x, context=context, return_sequence_features=True)
    assert out["sequence_features"].shape == (4, 64, 16)
    assert 0.02 <= float(out["event_rate"]) <= 0.40
    assert 0.0 <= float(out["active_fraction"]) <= 0.35
    burst_track = out["sequence_features"][..., 13]
    assert 0.02 <= float(burst_track.mean()) <= 0.40


def test_prdbn_homeostasis_ablation_moves_away_from_target_rate() -> None:
    x, context = _direct_lm_probe_inputs(batch=2, seq_len=32)
    target = 0.20
    calibrated = PRDBNCell(context_dim=context.shape[-1], target_burst_rate=target)
    ablated = PRDBNCell(context_dim=context.shape[-1], target_burst_rate=0.0, fatigue_gain=0.0, homeostasis_gain=0.0)
    calibrated_rate = float(calibrated(x, context=context)["event_rate"])
    ablated_rate = float(ablated(x, context=context)["event_rate"])
    assert abs(calibrated_rate - target) < abs(ablated_rate - target)


def test_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "smoke"
    cmd = [
        sys.executable,
        "prdbn_benchmark.py",
        "--models",
        "prdbn",
        "--seeds",
        "0",
        "--train-size",
        "64",
        "--val-size",
        "32",
        "--test-size",
        "32",
        "--seq-len",
        "64",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--device",
        "cpu",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert 0.0 <= summary[0]["mean_test_accuracy"] <= 1.0


def test_locked_shared_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "locked_smoke"
    shared_root = ROOT.parent / "shared_benchmark"
    cmd = [
        sys.executable,
        "prdbn_benchmark.py",
        "--models",
        "prdbn",
        "--dataset",
        "locked_shared",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--device",
        "cpu",
        "--shared-benchmark-dir",
        str(shared_root),
        "--shared-train-limit",
        "32",
        "--shared-val-limit",
        "16",
        "--shared-test-limit",
        "16",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert summary[0]["dataset"] == "locked_shared"
    assert summary[0]["benchmark_name"] == "locked_context_phase_window_v1"
    assert 0.0 <= summary[0]["mean_test_accuracy"] <= 1.0
