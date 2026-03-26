from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid_rdn_model import (  # noqa: E402
    HybridRDNSequenceModel,
    generate_multi_sine_data,
    generate_phase_language_data,
)


def test_dataset_shapes() -> None:
    x_reg, y_reg = generate_multi_sine_data(8, seq_len=32)
    x_tok, y_tok = generate_phase_language_data(8, seq_len=32)
    assert x_reg.shape == (8, 32, 1)
    assert y_reg.shape == (8, 32, 1)
    assert x_tok.shape == (8, 32)
    assert y_tok.shape == (8, 32)
    assert torch.is_floating_point(x_reg)
    assert x_tok.dtype == torch.long


def test_hybrid_forward_phase_language() -> None:
    x_tok, _ = generate_phase_language_data(4, seq_len=24)
    model = HybridRDNSequenceModel(input_size=14, hidden_size=20, output_size=14, branches=3, embedding_size=12)
    out = model(x_tok)
    assert out["predictions"].shape == (4, 24, 14)
    assert 0.0 <= float(out["active_fraction"]) <= 1.0
    assert 0.0 <= float(out["router_sparsity"]) <= 1.0
    assert 0.0 <= float(out["coherence"]) <= 1.0


def test_hybrid_forward_with_apical_selective_gate() -> None:
    x = torch.randn(4, 16, 5)
    apical = torch.randn(4, 16, 3)
    model = HybridRDNSequenceModel(
        input_size=5,
        hidden_size=12,
        output_size=1,
        branches=4,
        apical_size=3,
        apical_selective_gate=True,
        branch_periods=[4.0, 8.0, 16.0, 32.0],
    )
    out = model(x, apical=apical)
    assert out["predictions"].shape == (4, 16, 1)
    assert 0.0 <= float(out["event_rate"]) <= 1.0


def test_branch_router_reduces_effective_activity() -> None:
    x = torch.randn(4, 16, 5)
    apical = torch.randn(4, 16, 3)

    torch.manual_seed(0)
    routed = HybridRDNSequenceModel(
        input_size=5,
        hidden_size=12,
        output_size=1,
        branches=4,
        apical_size=3,
        apical_selective_gate=True,
        branch_router=True,
        branch_periods=[4.0, 8.0, 16.0, 32.0],
    )
    torch.manual_seed(0)
    unrouted = HybridRDNSequenceModel(
        input_size=5,
        hidden_size=12,
        output_size=1,
        branches=4,
        apical_size=3,
        apical_selective_gate=True,
        branch_router=False,
        branch_periods=[4.0, 8.0, 16.0, 32.0],
    )

    routed_out = routed(x, apical=apical)
    unrouted_out = unrouted(x, apical=apical)
    assert 0.0 <= float(routed_out["router_sparsity"]) <= 1.0
    assert float(routed_out["event_rate"]) <= float(unrouted_out["event_rate"]) + 1e-6
    assert float(routed_out["active_fraction"]) <= float(unrouted_out["active_fraction"]) + 1e-6


def test_cli_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        str(ROOT / "hybrid_rdn_benchmark.py"),
        "--task",
        "phase_language",
        "--models",
        "hybrid_rdn",
        "--seeds",
        "0",
        "--train-size",
        "64",
        "--val-size",
        "32",
        "--test-size",
        "32",
        "--seq-len",
        "32",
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


def test_cli_locked_shared_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "locked_shared_out"
    shared_root = ROOT.parent / "shared_benchmark"
    cmd = [
        sys.executable,
        str(ROOT / "hybrid_rdn_benchmark.py"),
        "--task",
        "locked_shared",
        "--models",
        "hybrid_rdn",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--batch-size",
        "32",
        "--device",
        "cpu",
        "--shared-root",
        str(shared_root),
        "--shared-train-limit",
        "64",
        "--shared-val-limit",
        "32",
        "--shared-test-limit",
        "32",
        "--shared-preprocess",
        "routed",
        "--shared-pool",
        "max",
        "--apical-selective-gate",
        "--branch-periods",
        "4",
        "8",
        "16",
        "32",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert summary[0]["task"] == "locked_shared"
