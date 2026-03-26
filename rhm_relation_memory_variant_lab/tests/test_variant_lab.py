from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rhm_relation_memory.rhm_model import generate_async_binding_data, generate_role_completion_data
from rhm_relation_memory_variant_lab.variant_models import (
    ChunkedVariantRHMModel,
    VARIANT_SPECS,
    build_variant_model,
)


def test_all_variants_forward_async_bind() -> None:
    torch.manual_seed(0)
    x, context, _ = generate_async_binding_data(4, seq_len=16, input_size=12, context_size=4)
    for variant_name in VARIANT_SPECS:
        model = build_variant_model(
            variant_name,
            input_size=12,
            context_size=4,
            hidden_size=24,
            num_entities=8,
            num_relation_cells=10,
        )
        output = model(x, context, return_sequence_features=True, return_diagnostics=True)
        assert output["logits"].shape == (4,)
        assert output["sequence_features"].shape == (4, 16, (model.hidden_size * 2) + 2)
        diagnostics = output["diagnostics"]
        assert diagnostics["read_focus_trace"].shape == (4, 16)
        assert diagnostics["relation_gate_trace"].shape == (4, 16)
        assert diagnostics["cell_usage"].shape == (4, model.num_relation_cells)


def test_all_variants_forward_role_completion() -> None:
    torch.manual_seed(0)
    x, context, _ = generate_role_completion_data(4, seq_len=12, input_size=18, context_size=18)
    for variant_name in VARIANT_SPECS:
        model = build_variant_model(
            variant_name,
            input_size=18,
            context_size=18,
            hidden_size=24,
            num_entities=8,
            num_relation_cells=10,
        )
        output = model(x, context, return_diagnostics=True)
        diagnostics = output["diagnostics"]
        assert float(diagnostics["role_focus_trace"].mean().item()) > 0.0
        assert float(diagnostics["retention_trace"].mean().item()) >= 0.82
        assert float(diagnostics["stale_write_trace"].mean().item()) >= 0.0


def test_chunked_variant_builder_returns_chunked_model() -> None:
    model = build_variant_model(
        "surprise_role_gate_microcells_stride3_lazyentities",
        input_size=12,
        context_size=4,
        hidden_size=24,
        num_entities=8,
        num_relation_cells=8,
    )
    assert isinstance(model, ChunkedVariantRHMModel)
