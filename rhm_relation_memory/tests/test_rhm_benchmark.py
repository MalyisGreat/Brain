from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(r"e:\DEVNEW\workspace\20260323_resonant_moonshot")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rhm_relation_memory.rhm_benchmark import run_native_task
from rhm_relation_memory.rhm_model import (
    ResonantHypergraphMemoryModel,
    generate_async_binding_data,
    generate_role_completion_data,
)


ROOT = Path(r"e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory")
BENCHMARK = ROOT / "rhm_benchmark.py"
SHARED_ROOT = Path(r"e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark")


def test_primary_model_forward_contract() -> None:
    torch.manual_seed(0)
    model = ResonantHypergraphMemoryModel(input_size=12, context_size=4, hidden_size=24)
    x = torch.randn(5, 16, 12)
    context = torch.randn(5, 4)
    output = model(x, context, return_sequence_features=True, return_diagnostics=True)
    assert set(output) >= {"logits", "event_rate", "active_fraction", "coherence", "router_sparsity", "sequence_features", "diagnostics"}
    assert output["logits"].shape == (5,)
    assert output["sequence_features"].shape == (5, 16, (model.hidden_size * 2) + 2)
    diagnostics = output["diagnostics"]
    assert diagnostics["write_gate_trace"].shape == (5, 16)
    assert diagnostics["read_focus_trace"].shape == (5, 16)
    assert diagnostics["role_focus_trace"].shape == (5, 16)
    assert diagnostics["role_address_trace"].shape == (5, 16)
    assert diagnostics["novelty_trace"].shape == (5, 16)
    assert diagnostics["memory_surprise_trace"].shape == (5, 16)
    assert diagnostics["retention_trace"].shape == (5, 16)
    assert diagnostics["stale_write_trace"].shape == (5, 16)
    assert diagnostics["cell_usage"].shape == (5, model.num_relation_cells)
    assert 0.0 <= float(output["coherence"]) <= 1.0
    assert 0.0 <= float(output["router_sparsity"]) <= 1.0


def test_native_generators_shapes() -> None:
    x_async, c_async, y_async = generate_async_binding_data(8, seq_len=24, input_size=12, context_size=4)
    assert x_async.shape == (8, 24, 12)
    assert c_async.shape == (8, 4)
    assert y_async.shape == (8,)

    x_rel, c_rel, y_rel = generate_role_completion_data(8, seq_len=12, input_size=18, context_size=18)
    assert x_rel.shape == (8, 12, 18)
    assert c_rel.shape == (8, 18)
    assert y_rel.shape == (8,)


def test_relation_memory_diagnostics_track_usage_and_phase() -> None:
    torch.manual_seed(0)
    model = ResonantHypergraphMemoryModel(input_size=18, context_size=18, hidden_size=24)
    x, context, _ = generate_role_completion_data(6, seq_len=14, input_size=18, context_size=18)
    output = model(x, context, return_sequence_features=True, return_diagnostics=True)
    diagnostics = output["diagnostics"]

    cell_usage = diagnostics["cell_usage"]
    cell_coherence = diagnostics["cell_coherence"]
    read_focus = diagnostics["read_focus_trace"]
    role_focus = diagnostics["role_focus_trace"]
    role_address = diagnostics["role_address_trace"]
    phase_match = diagnostics["phase_match_trace"]
    active_fraction = diagnostics["active_cell_fraction_trace"]
    retention_trace = diagnostics["retention_trace"]
    stale_write_trace = diagnostics["stale_write_trace"]

    assert torch.all(cell_usage >= 0.0)
    assert torch.all(cell_coherence >= 0.0)
    assert torch.all(read_focus >= 0.0)
    assert torch.all(read_focus <= 1.0)
    assert float(cell_usage.max().item()) > float(cell_usage.mean().item())
    assert float(cell_coherence.max().item()) > float(cell_coherence.mean().item())
    assert float(read_focus.mean().item()) > (1.0 / model.num_relation_cells)
    assert float(role_focus.mean().item()) > (1.0 / model.num_roles)
    assert float(role_address.abs().mean().item()) > 1.0e-4
    assert float(phase_match.abs().mean().item()) > 1.0e-4
    assert float(active_fraction.mean().item()) > 0.0
    assert torch.all(retention_trace >= 0.82)
    assert torch.all(retention_trace <= 0.995)
    assert torch.all(stale_write_trace >= 0.0)
    assert torch.all(stale_write_trace <= 1.0)


def test_default_read_path_is_sharpened_and_uses_two_bands() -> None:
    torch.manual_seed(0)
    model = ResonantHypergraphMemoryModel(input_size=12, context_size=4, hidden_size=24)
    x, context, _ = generate_async_binding_data(6, seq_len=18, input_size=12, context_size=4)
    output = model(x, context, return_diagnostics=True)
    diagnostics = output["diagnostics"]

    assert model.num_bands == 2
    assert float(diagnostics["read_focus_trace"].mean().item()) >= 0.15


def test_memory_read_ablation_zeroes_memory_sequence_slice() -> None:
    torch.manual_seed(0)
    model = ResonantHypergraphMemoryModel(input_size=12, context_size=4, hidden_size=24)
    x, context, _ = generate_async_binding_data(4, seq_len=18, input_size=12, context_size=4)

    full_output = model(x, context, return_sequence_features=True)
    ablated_output = model(x, context, return_sequence_features=True, memory_read_scale=0.0)

    full_memory_slice = full_output["sequence_features"][:, :, model.hidden_size : (model.hidden_size * 2)]
    ablated_memory_slice = ablated_output["sequence_features"][:, :, model.hidden_size : (model.hidden_size * 2)]
    ablated_scalar_slice = ablated_output["sequence_features"][:, :, -2:]

    assert torch.any(full_memory_slice.abs() > 1.0e-6)
    assert torch.allclose(ablated_memory_slice, torch.zeros_like(ablated_memory_slice), atol=1.0e-6)
    assert torch.allclose(ablated_scalar_slice, torch.zeros_like(ablated_scalar_slice), atol=1.0e-6)


def test_native_smoke_runs() -> None:
    summary = run_native_task(
        task="async_bind",
        model_name="rhm",
        seed=0,
        device="cpu",
        epochs=1,
        hidden_size=24,
        lr=3e-3,
    )
    assert 0.0 <= summary.test_accuracy <= 1.0
    assert summary.params > 0
    assert 0.0 <= summary.aux_metrics.get("coherence", 0.0) <= 1.0
    assert 0.0 <= summary.aux_metrics.get("router_sparsity", 0.0) <= 1.0


def test_locked_shared_cli_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "locked_shared"
    cmd = [
        sys.executable,
        str(BENCHMARK),
        "--task",
        "locked_shared",
        "--models",
        "rhm",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--hidden-size",
        "24",
        "--max-train-batches",
        "1",
        "--max-eval-batches",
        "1",
        "--shared-root",
        str(SHARED_ROOT),
        "--output-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload
    assert "test_accuracy" in payload[0]
