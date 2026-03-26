from __future__ import annotations

from pathlib import Path
import sys

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT.parent))

from synthesis_resonant_relation_transport.model import SynthesisByteLM
from synthesis_resonant_relation_transport.toy_lm import (
    DEFAULT_VOCAB_SIZE,
    build_toy_dataloaders,
    train_and_evaluate_variant,
)


def test_forward_shapes_and_metrics() -> None:
    model = SynthesisByteLM(vocab_size=DEFAULT_VOCAB_SIZE, max_seq_len=48)
    input_ids = torch.randint(0, DEFAULT_VOCAB_SIZE - 1, (4, 48))
    output = model(input_ids)
    assert output["logits"].shape == (4, 48, DEFAULT_VOCAB_SIZE)
    assert output["sequence_features"].shape[:2] == (4, 48)
    assert 0.0 <= float(output["event_rate"].item()) <= 1.0
    assert 0.0 <= float(output["active_fraction"].item()) <= 1.0
    assert 0.0 <= float(output["router_sparsity"].item()) <= 1.0


def test_tiny_training_reduces_validation_loss() -> None:
    result = train_and_evaluate_variant(
        variant="full",
        steps=12,
        train_samples=96,
        val_samples=48,
        batch_size=16,
        seed=7,
        device="cpu",
    )
    assert result["final_loss"] < result["initial_loss"]


def test_ablation_variants_build_and_learn() -> None:
    full = train_and_evaluate_variant(
        variant="full",
        steps=16,
        train_samples=128,
        val_samples=48,
        batch_size=16,
        seed=11,
        device="cpu",
    )
    no_memory = train_and_evaluate_variant(
        variant="no_memory",
        steps=16,
        train_samples=128,
        val_samples=48,
        batch_size=16,
        seed=11,
        device="cpu",
    )
    assert full["loss_drop"] > 0.0
    assert no_memory["loss_drop"] > 0.0
    assert full["read_strength"] >= 0.0


def test_dataloader_shapes() -> None:
    train_loader, _ = build_toy_dataloaders(train_samples=32, val_samples=16, batch_size=8, seed=3)
    batch = next(iter(train_loader))
    assert batch.input_ids.shape == (8, 48)
    assert batch.target_ids.shape == (8, 48)
