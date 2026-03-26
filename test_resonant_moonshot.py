from pathlib import Path
import json
import subprocess
import sys

import torch

from resonant_moonshot import (
    GRUBaseline,
    OscillatorRNN,
    PhaseGatedDendriticResonator,
    generate_resonant_sequence_data,
)


def test_dataset_shapes() -> None:
    x, y = generate_resonant_sequence_data(8, seq_len=48, obs_len=12)
    assert x.shape == (8, 48, 6)
    assert y.shape == (8,)
    assert torch.all((y == 0.0) | (y == 1.0))


def test_model_forwards() -> None:
    x, _ = generate_resonant_sequence_data(4, seq_len=48, obs_len=12)
    for model in [GRUBaseline(), OscillatorRNN(), PhaseGatedDendriticResonator()]:
        out = model(x)
        assert out["logits"].shape == (4,)
        assert 0.0 <= float(out["active_fraction"]) <= 1.0


def test_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "results"
    cmd = [
        sys.executable,
        "resonant_moonshot.py",
        "--models",
        "gru",
        "pgdr",
        "--seeds",
        "0",
        "--train-size",
        "128",
        "--val-size",
        "64",
        "--test-size",
        "64",
        "--seq-len",
        "48",
        "--epochs",
        "2",
        "--batch-size",
        "32",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=Path(__file__).parent)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 2
