from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PolarisTaskSpec:
    name: str
    seq_len: int
    input_size: int = 8
    context_size: int = 4
    train_size: int = 512
    val_size: int = 128
    test_size: int = 128


TASK_SPECS: dict[str, PolarisTaskSpec] = {
    "phase_context": PolarisTaskSpec(name="phase_context", seq_len=72),
    "async_multimodal": PolarisTaskSpec(name="async_multimodal", seq_len=80),
    "role_completion": PolarisTaskSpec(name="role_completion", seq_len=64),
}


def task_names() -> list[str]:
    return list(TASK_SPECS.keys())


def _randn(shape: tuple[int, ...], *, generator: torch.Generator, scale: float) -> torch.Tensor:
    return scale * torch.randn(*shape, generator=generator, dtype=torch.float32)


def _pick(rng: random.Random, values: list[int] | tuple[int, ...]) -> int:
    return values[rng.randrange(len(values))]


def _candidate_starts(mask: torch.Tensor, interval: int) -> list[int]:
    seq_len = int(mask.shape[0])
    starts: list[int] = []
    for t in range(seq_len - interval):
        if bool(mask[t]) and bool(mask[t + interval]):
            starts.append(t)
    return starts


def generate_phase_context_data(
    n_samples: int,
    *,
    seq_len: int,
    seed: int,
    input_size: int = 8,
    context_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if input_size < 8 or context_size < 4:
        raise ValueError("phase_context requires input_size>=8 and context_size>=4")

    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    x = _randn((n_samples, seq_len, input_size), generator=generator, scale=0.035)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    t_axis = torch.arange(seq_len, dtype=torch.float32)
    preferred_interval = 5
    wrong_intervals = (2, 8, 11)
    phase_width = math.cos(0.48)

    for idx in range(n_samples):
        family = rng.randrange(2)
        phase_slot = rng.randrange(2)
        label = float(rng.randrange(2))
        context[idx, family] = 1.0
        context[idx, 2] = float(phase_slot)
        context[idx, 3] = 1.0
        y[idx] = label

        phase_offset = rng.random() * 2.0 * math.pi
        slow_phase = (2.0 * math.pi * t_axis / 24.0) + phase_offset
        x[idx, :, 4] = torch.sin(slow_phase)
        x[idx, :, 5] = torch.cos(slow_phase)
        preferred_mask = x[idx, :, 5] > phase_width
        opposite_mask = x[idx, :, 5] < -phase_width
        active_mask = preferred_mask if phase_slot == 0 else opposite_mask
        wrong_mask = opposite_mask if phase_slot == 0 else preferred_mask

        if label > 0.5:
            interval = preferred_interval
            amplitude = 0.7
            mask = active_mask
        else:
            violation = rng.choice(["interval", "phase", "amplitude"])
            interval = preferred_interval if violation != "interval" else _pick(rng, wrong_intervals)
            amplitude = 0.7 if violation != "amplitude" else rng.choice([0.18, 1.3])
            mask = active_mask if violation != "phase" else wrong_mask

        starts = _candidate_starts(mask, interval)
        start = rng.choice(starts) if starts else rng.randrange(max(1, seq_len - interval - 1))
        x[idx, start, family] += amplitude
        x[idx, start + interval, family] += amplitude

        distractor_family = 1 - family
        d_interval = _pick(rng, wrong_intervals)
        d_mask = wrong_mask if label > 0.5 else active_mask
        d_starts = _candidate_starts(d_mask, d_interval)
        if d_starts:
            d_start = rng.choice(d_starts)
            x[idx, d_start, 2 + distractor_family] += 0.6
            x[idx, d_start + d_interval, 2 + distractor_family] += 0.6

        surprise_time = rng.randrange(seq_len)
        x[idx, surprise_time, 6] += 0.35
        x[idx, :, 7] += 0.02 * torch.linspace(-1.0, 1.0, seq_len)

    return x, context, y


def generate_async_multimodal_data(
    n_samples: int,
    *,
    seq_len: int,
    seed: int,
    input_size: int = 8,
    context_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if input_size < 8 or context_size < 4:
        raise ValueError("async_multimodal requires input_size>=8 and context_size>=4")

    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    x = _randn((n_samples, seq_len, input_size), generator=generator, scale=0.03)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    t_axis = torch.arange(seq_len, dtype=torch.float32)
    source_patterns = torch.tensor(
        [
            [1.0, 0.2],
            [0.2, 1.0],
            [0.7, 0.7],
        ],
        dtype=torch.float32,
    )
    phase_width = math.cos(0.45)

    for idx in range(n_samples):
        source = rng.randrange(3)
        matched = float(rng.randrange(2))
        phase_slot = rng.randrange(2)
        delay_bucket = rng.randrange(2)
        context[idx, 0] = float(source == 0)
        context[idx, 1] = float(source == 1)
        context[idx, 2] = float(phase_slot)
        context[idx, 3] = float(delay_bucket)
        y[idx] = matched

        phase_offset = rng.random() * 2.0 * math.pi
        slow_phase = (2.0 * math.pi * t_axis / 28.0) + phase_offset
        x[idx, :, 4] = torch.sin(slow_phase)
        x[idx, :, 5] = torch.cos(slow_phase)
        preferred_mask = x[idx, :, 5] > phase_width
        opposite_mask = x[idx, :, 5] < -phase_width
        active_mask = preferred_mask if phase_slot == 0 else opposite_mask
        wrong_mask = opposite_mask if phase_slot == 0 else preferred_mask

        vis_time = rng.randrange(6, 16)
        audio_gap = 18 if delay_bucket == 0 else 28
        aud_time = min(seq_len - 6, vis_time + audio_gap)

        visual_pattern = source_patterns[source]
        audio_source = source if matched > 0.5 else (source + rng.randrange(1, 3)) % 3
        audio_pattern = source_patterns[audio_source]

        if not bool(active_mask[vis_time]):
            candidates = [t for t in range(6, 16) if bool(active_mask[t])]
            vis_time = rng.choice(candidates) if candidates else vis_time
        if not bool(active_mask[aud_time]) and matched > 0.5:
            candidates = [t for t in range(24, seq_len - 6) if bool(active_mask[t])]
            aud_time = rng.choice(candidates) if candidates else aud_time

        for offset in range(2):
            x[idx, vis_time + offset, 0:2] += 0.75 * visual_pattern
            x[idx, aud_time + offset, 2:4] += 0.75 * audio_pattern

        distractor_time = rng.randrange(18, seq_len - 8)
        distractor_pattern = source_patterns[(source + 1) % 3]
        distractor_mask = wrong_mask if matched > 0.5 else active_mask
        if bool(distractor_mask[distractor_time]):
            x[idx, distractor_time, 6] += 0.5
            x[idx, distractor_time + 1, 0:2] += 0.3 * distractor_pattern
            x[idx, distractor_time + 2, 2:4] += 0.3 * distractor_pattern.flip(0)

        x[idx, :, 7] += 0.04 * torch.sin(2.0 * math.pi * t_axis / float(11 + source))

    return x, context, y


def generate_role_completion_data(
    n_samples: int,
    *,
    seq_len: int,
    seed: int,
    input_size: int = 8,
    context_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if input_size < 8 or context_size < 4:
        raise ValueError("role_completion requires input_size>=8 and context_size>=4")

    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    x = _randn((n_samples, seq_len, input_size), generator=generator, scale=0.02)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    roles = torch.eye(3, dtype=torch.float32)
    entities = torch.eye(4, dtype=torch.float32)

    def write_packet(sample: torch.Tensor, t: int, entity_idx: int, role_idx: int, relation_sign: float) -> None:
        sample[t, 0:4] += entities[entity_idx]
        sample[t, 4:7] += roles[role_idx]
        sample[t, 7] += relation_sign

    for idx in range(n_samples):
        relation_sign = rng.choice([-1.0, 1.0])
        giver = rng.randrange(4)
        receiver = (giver + rng.randrange(1, 4)) % 4
        item = (receiver + rng.randrange(1, 4)) % 4
        distractor_receiver = (receiver + rng.randrange(1, 4)) % 4
        label = float(rng.randrange(2))
        candidate = receiver if label > 0.5 else distractor_receiver
        context[idx] = entities[candidate]
        y[idx] = label

        main_start = rng.randrange(4, 10)
        distractor_start = rng.randrange(18, 28)
        query_start = seq_len - 8

        write_packet(x[idx], main_start + 0, giver, 0, relation_sign)
        write_packet(x[idx], main_start + 2, receiver, 1, relation_sign)
        write_packet(x[idx], main_start + 4, item, 2, relation_sign)

        other_giver = (giver + rng.randrange(1, 4)) % 4
        other_item = (item + rng.randrange(1, 4)) % 4
        write_packet(x[idx], distractor_start + 0, other_giver, 0, -relation_sign)
        write_packet(x[idx], distractor_start + 2, distractor_receiver, 1, -relation_sign)
        write_packet(x[idx], distractor_start + 4, other_item, 2, -relation_sign)

        write_packet(x[idx], query_start + 0, giver, 0, relation_sign)
        write_packet(x[idx], query_start + 2, item, 2, relation_sign)
        x[idx, query_start + 4, 6] += 0.8

    return x, context, y


def build_task_splits(
    task_name: str,
    *,
    train_size: int | None = None,
    val_size: int | None = None,
    test_size: int | None = None,
    base_seed: int = 0,
) -> tuple[
    PolarisTaskSpec,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    if task_name not in TASK_SPECS:
        raise KeyError(f"Unsupported POLARIS task: {task_name}")
    spec = TASK_SPECS[task_name]
    train_n = train_size or spec.train_size
    val_n = val_size or spec.val_size
    test_n = test_size or spec.test_size

    generators = {
        "phase_context": generate_phase_context_data,
        "async_multimodal": generate_async_multimodal_data,
        "role_completion": generate_role_completion_data,
    }
    generator = generators[task_name]
    train = generator(
        train_n,
        seq_len=spec.seq_len,
        seed=base_seed + 11,
        input_size=spec.input_size,
        context_size=spec.context_size,
    )
    val = generator(
        val_n,
        seq_len=spec.seq_len,
        seed=base_seed + 23,
        input_size=spec.input_size,
        context_size=spec.context_size,
    )
    test = generator(
        test_n,
        seq_len=spec.seq_len,
        seed=base_seed + 37,
        input_size=spec.input_size,
        context_size=spec.context_size,
    )
    return spec, train, val, test
