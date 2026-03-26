from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mosaic_pacer.mosaic_pacer_benchmark import run_single
from mosaic_pacer.mosaic_pacer_model import MosaicPacerSequenceModel
from mosaic_pacer.mosaic_pacer_tasks import (
    generate_multimodal_bind_data,
    generate_phase_match_data,
    generate_role_completion_data,
)


def test_model_contract() -> None:
    model = MosaicPacerSequenceModel(input_size=8, context_size=4, hidden_size=16)
    x = torch.randn(3, 32, 8)
    context = torch.randn(3, 4)
    output = model(x, context)
    assert output["logits"].shape == (3,)


def test_task_shapes() -> None:
    for generator in (generate_phase_match_data, generate_multimodal_bind_data, generate_role_completion_data):
        x, context, y = generator(10, seq_len=24, input_size=8, context_size=4)
        assert x.shape == (10, 24, 8)
        assert context.shape == (10, 4)
        assert y.shape == (10,)


def test_benchmark_smoke_phase(tmp_path: Path) -> None:
    summary = run_single(
        task="phase_match",
        model_name="mosaic_pacer",
        seed=0,
        epochs=1,
        batch_size=8,
        hidden_size=16,
        train_size=24,
        val_size=8,
        test_size=8,
        output_dir=tmp_path,
    )
    assert 0.0 <= summary.test_accuracy <= 1.0
    assert (tmp_path / "phase_match" / "phase_match_seed0.json").exists()


def test_benchmark_smoke_multimodal(tmp_path: Path) -> None:
    summary = run_single(
        task="multimodal_bind",
        model_name="gru",
        seed=0,
        epochs=1,
        batch_size=8,
        hidden_size=16,
        train_size=24,
        val_size=8,
        test_size=8,
        output_dir=tmp_path,
    )
    assert 0.0 <= summary.test_accuracy <= 1.0
