from pathlib import Path
import json
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
SHARED_BENCHMARK = WORKSPACE_ROOT / "shared_benchmark"


def test_completion_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "completion_smoke"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--dataset",
        "completion",
        "--variants",
        "conservative",
        "synthesis",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--train-samples",
        "96",
        "--val-samples",
        "32",
        "--test-samples",
        "32",
        "--device",
        "cpu",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 2


def test_locked_suite_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "suite_smoke"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--dataset",
        "locked_suite",
        "--variants",
        "synthesis",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--max-train-batches",
        "1",
        "--max-eval-batches",
        "1",
        "--device",
        "cpu",
        "--shared-benchmark-dir",
        str(SHARED_BENCHMARK),
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
