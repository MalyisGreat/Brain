from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polaris_crpn_model import PolarisCrpnSequenceModel
from polaris_tasks import build_task_splits, task_names


def test_task_generators_have_expected_shapes() -> None:
    for task in task_names():
        spec, train_split, _, _ = build_task_splits(task, train_size=16, val_size=8, test_size=8, base_seed=7)
        x, context, y = train_split
        assert x.shape == (16, spec.seq_len, spec.input_size)
        assert context.shape == (16, spec.context_size)
        assert y.shape == (16,)


def test_model_forward_signature() -> None:
    x = torch.randn(4, 24, 8)
    context = torch.randn(4, 4)
    model = PolarisCrpnSequenceModel(input_size=8, context_size=4, hidden_size=24, num_lobes=3, branches_per_lobe=3)
    out = model(x, context)
    assert out["logits"].shape == (4,)
    assert 0.0 <= float(out["event_rate"]) <= 1.0
    assert 0.0 <= float(out["active_fraction"]) <= 1.0


def test_cli_phase_context_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "phase_context_out"
    cmd = [
        sys.executable,
        str(ROOT / "polaris_benchmark.py"),
        "--task",
        "phase_context",
        "--seeds",
        "0",
        "--train-size",
        "64",
        "--val-size",
        "32",
        "--test-size",
        "32",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--hidden-size",
        "24",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert summary[0]["task"] == "phase_context"


def test_cli_suite_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "suite_out"
    cmd = [
        sys.executable,
        str(ROOT / "polaris_benchmark.py"),
        "--task",
        "suite",
        "--seeds",
        "0",
        "--train-size",
        "48",
        "--val-size",
        "24",
        "--test-size",
        "24",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--hidden-size",
        "20",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    suite_summary = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert set(suite_summary["tasks"].keys()) == set(task_names())
