from __future__ import annotations

import math
import random

import torch
from torch import Tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_codebook(size: int, dim: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    codebook = torch.randn(size, dim, generator=generator)
    return codebook / (codebook.norm(dim=-1, keepdim=True) + 1e-6)


def generate_phase_match_data(
    n_samples: int,
    *,
    seq_len: int = 64,
    input_size: int = 8,
    context_size: int = 4,
    noise_std: float = 0.04,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    x = noise_std * torch.randn(n_samples, seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    t_axis = torch.arange(seq_len, dtype=torch.float32)

    for idx in range(n_samples):
        same_phase = float(random.choice([0, 1]))
        y[idx] = same_phase
        freq_class = random.randrange(2)
        period = 10.0 if freq_class == 0 else 15.0
        context[idx, freq_class] = 1.0
        phase_offset = random.random() * 2.0 * math.pi
        delta = 0.0 if same_phase > 0.5 else math.pi / 2.0
        stream_a = torch.sin((2.0 * math.pi / period) * t_axis + phase_offset)
        stream_b = torch.sin((2.0 * math.pi / period) * t_axis + phase_offset + delta)
        x[idx, :, 0] += stream_a
        x[idx, :, 1] += stream_b
        x[idx, :, 4] = torch.sin((2.0 * math.pi / 28.0) * t_axis + phase_offset)
        x[idx, :, 5] = torch.cos((2.0 * math.pi / 28.0) * t_axis + phase_offset)
        context[idx, 2] = math.cos(delta)
        context[idx, 3] = math.sin(delta)

    return x.to(device), context.to(device), y.to(device)


def generate_multimodal_bind_data(
    n_samples: int,
    *,
    seq_len: int = 72,
    input_size: int = 8,
    context_size: int = 4,
    noise_std: float = 0.04,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    x = noise_std * torch.randn(n_samples, seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    codebook = _make_codebook(5, 2, seed=77)
    t_axis = torch.arange(seq_len, dtype=torch.float32)

    for idx in range(n_samples):
        source_a = random.randrange(5)
        same_object = float(random.choice([0, 1]))
        source_b = source_a if same_object > 0.5 else random.choice([j for j in range(5) if j != source_a])
        y[idx] = same_object

        delay_class = random.randrange(2)
        delay = 10 if delay_class == 0 else 18
        phase_slot = random.randrange(2)
        context[idx, delay_class] = 1.0
        context[idx, 2] = float(phase_slot)

        phase_offset = random.random() * 2.0 * math.pi
        slow = (2.0 * math.pi / 24.0) * t_axis + phase_offset
        x[idx, :, 6] = torch.sin(slow)
        x[idx, :, 7] = torch.cos(slow)
        valid_mask = x[idx, :, 7] > 0.55 if phase_slot == 0 else x[idx, :, 7] < -0.55
        start_choices = [t for t in range(4, seq_len - delay - 4) if bool(valid_mask[t]) and bool(valid_mask[t + delay])]
        start = random.choice(start_choices) if start_choices else 8
        x[idx, start:start + 2, 0:2] += codebook[source_a]
        x[idx, start + delay:start + delay + 2, 2:4] += codebook[source_b]
        context[idx, 3] = float(delay) / float(seq_len)

    return x.to(device), context.to(device), y.to(device)


def generate_role_completion_data(
    n_samples: int,
    *,
    seq_len: int = 56,
    input_size: int = 8,
    context_size: int = 4,
    noise_std: float = 0.03,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    x = noise_std * torch.randn(n_samples, seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    entities = _make_codebook(6, 4, seed=91)
    roles = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    for idx in range(n_samples):
        giver, receiver, item = random.sample(range(6), 3)
        candidate_correct = float(random.choice([0, 1]))
        candidate = receiver if candidate_correct > 0.5 else random.choice([j for j in range(6) if j != receiver])
        y[idx] = candidate_correct

        relation_type = random.randrange(2)
        context[idx, relation_type] = 1.0
        context[idx, 2] = 1.0
        context[idx, 3] = 0.0 if candidate_correct > 0.5 else 1.0

        raw_steps = torch.linspace(2, max(3, seq_len - 3), steps=6)
        steps = [min(seq_len - 1, int(round(step.item()))) for step in raw_steps]
        for step_idx in range(1, len(steps)):
            steps[step_idx] = min(seq_len - 1, max(steps[step_idx], steps[step_idx - 1] + 1))
        triplet = [(giver, 0), (receiver, 1), (item, 2)]
        for (entity_idx, role_idx), step in zip(triplet, steps[:3]):
            x[idx, step, 0:4] += entities[entity_idx]
            x[idx, step, 4:6] += roles[role_idx]
        x[idx, steps[3], 0:4] += entities[giver]
        x[idx, steps[3], 4:6] += roles[0]
        x[idx, steps[4], 0:4] += entities[item]
        x[idx, steps[4], 4:6] += roles[2]
        x[idx, steps[5], 0:4] += entities[candidate]
        x[idx, steps[5], 4:6] += roles[1]

    return x.to(device), context.to(device), y.to(device)
