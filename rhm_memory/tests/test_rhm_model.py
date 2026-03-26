from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from rhm_memory.rhm_model import ResonantHypergraphMemoryModel
from rhm_memory.synthetic_completion import CompletionTaskConfig, feature_sizes, generate_completion_split
from rhm_memory.suite_adapter import build_suite_model


def test_completion_generator_shapes() -> None:
    config = CompletionTaskConfig(num_entities=6, num_relations=4, seq_len=6, num_writes=4)
    input_size, context_size = feature_sizes(config)
    x, context, y = generate_completion_split(8, config=config, seed=7)
    assert x.shape == (8, config.seq_len, input_size)
    assert context.shape == (8, context_size)
    assert y.shape == (8,)
    assert torch.all((y == 0.0) | (y == 1.0))


def test_primary_model_forward_contract() -> None:
    config = CompletionTaskConfig(num_entities=6, num_relations=4, seq_len=6, num_writes=4)
    input_size, context_size = feature_sizes(config)
    x, context, _ = generate_completion_split(4, config=config, seed=3)
    model = ResonantHypergraphMemoryModel(
        input_size=input_size,
        context_size=context_size,
        hidden_size=32,
        num_cells=12,
        num_bands=3,
        variant="synthesis",
    )
    output = model(x, context)
    assert output["logits"].shape == (4,)
    assert 0.0 <= float(output["event_rate"]) <= 1.0
    assert 0.0 <= float(output["active_fraction"]) <= 1.0
    assert 0.0 <= float(output["mask_sparsity"]) <= 1.0


def test_suite_adapter_forward_contract() -> None:
    model = build_suite_model("locked_context_phase_window_v1", 4, 3)
    output = model(torch.randn(2, 16, 4), torch.randn(2, 3))
    assert output["logits"].shape == (2,)
