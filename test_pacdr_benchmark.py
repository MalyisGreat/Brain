from pathlib import Path
import json
import subprocess
import sys

import torch

from pacdr_benchmark import PACDRClassifier, generate_nested_pac_data


def test_nested_pac_data_shapes() -> None:
    x, y = generate_nested_pac_data(8, seq_len=64)
    assert x.shape == (8, 64, 4)
    assert y.shape == (8,)
    assert torch.all((y == 0.0) | (y == 1.0))


def test_pacdr_forward() -> None:
    x, _ = generate_nested_pac_data(4, seq_len=64)
    model = PACDRClassifier()
    out = model(x)
    assert out["logits"].shape == (4,)
    assert 0.0 <= float(out["active_fraction"]) <= 1.0


def test_pacdr_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "pacdr_results"
    cmd = [
        sys.executable,
        "pacdr_benchmark.py",
        "--models",
        "pgdr",
        "pacdr",
        "--seeds",
        "0",
        "--train-size",
        "128",
        "--val-size",
        "64",
        "--test-size",
        "64",
        "--seq-len",
        "64",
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


def test_pacdr_locked_benchmark(tmp_path: Path) -> None:
    output_dir = tmp_path / "locked"
    cmd = [
        sys.executable,
        "pacdr_benchmark.py",
        "--use-locked-benchmark",
        "--locked-root",
        "shared_benchmark",
        "--locked-epochs",
        "1",
        "--locked-seeds",
        "0",
        "--locked-train-batch-size",
        "8",
        "--locked-eval-batch-size",
        "16",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=Path(__file__).parent)
    locked_summary = json.loads((output_dir / "locked_summary.json").read_text(encoding="utf-8"))
    assert len(locked_summary) == 1
    assert "test_accuracy" in locked_summary[0]
