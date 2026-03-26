from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class SuiteTaskSpec:
    name: str
    family: str
    description: str
    seq_len: int = 96
    input_dim: int = 8
    context_dim: int = 4
    train_seed: int = 31415
    val_seed: int = 27182
    test_seed: int = 16180
    train_size: int = 512
    val_size: int = 128
    test_size: int = 128
    slow_period: int = 32
    phase_width: float = 0.42
    preferred_interval: int = 4
    alt_interval: int = 7
    wrong_intervals: tuple[int, ...] = (2, 6, 9)
    noise_std: float = 0.035
    distractors_train: int = 1
    distractors_test: int = 3
    num_entities: int = 8
    tags: tuple[str, ...] = ()


LOCAL_MOTIF_CONTROL_SPEC = SuiteTaskSpec(
    name="local_motif_control_v1",
    family="control",
    description="Easy sanity-control task with local motif recognition under distractors.",
    seq_len=64,
    slow_period=20,
    preferred_interval=3,
    alt_interval=5,
    wrong_intervals=(2, 4, 6),
    noise_std=0.02,
    distractors_train=1,
    distractors_test=2,
    tags=("control", "local", "sanity"),
)
PHASE_CONTEXT_SPEC = SuiteTaskSpec(
    name="phase_context_binding_v2",
    family="temporal_phase",
    description="Detect the correct interval only when it lands in the context-selected phase window.",
    seq_len=96,
    slow_period=28,
    preferred_interval=4,
    alt_interval=6,
    wrong_intervals=(2, 7, 9),
    noise_std=0.03,
    distractors_train=2,
    distractors_test=4,
    tags=("phase", "temporal", "gating"),
)
INTERVAL_XOR_SPEC = SuiteTaskSpec(
    name="interval_xor_binding_v1",
    family="temporal_resonance",
    description="Classify the XOR of a fast and slow interval class under timing jitter and distractors.",
    seq_len=112,
    slow_period=36,
    preferred_interval=3,
    alt_interval=5,
    wrong_intervals=(6, 9, 13),
    noise_std=0.03,
    distractors_train=2,
    distractors_test=4,
    tags=("temporal", "resonance", "multi_timescale"),
)
ASYNC_BINDING_SPEC = SuiteTaskSpec(
    name="async_multimodal_binding_v1",
    family="multimodal_binding",
    description="Bind asynchronous packets across modalities and reject matched-looking distractors.",
    seq_len=112,
    slow_period=30,
    preferred_interval=4,
    alt_interval=8,
    wrong_intervals=(3, 6, 10),
    noise_std=0.035,
    distractors_train=2,
    distractors_test=5,
    tags=("multimodal", "binding", "asynchronous"),
)
INVERSE_RELATION_SPEC = SuiteTaskSpec(
    name="inverse_relation_completion_v1",
    family="relational_inverse",
    description="Complete the missing endpoint of a binary relation in either query direction.",
    seq_len=104,
    slow_period=30,
    preferred_interval=4,
    alt_interval=6,
    wrong_intervals=(3, 7, 10),
    noise_std=0.025,
    distractors_train=1,
    distractors_test=3,
    tags=("relation", "inverse", "reversal"),
)
ROLE_COMPLETION_SPEC = SuiteTaskSpec(
    name="relational_role_completion_v1",
    family="relational_roles",
    description="Complete the missing role in a ternary relation with overlapping distractor entities.",
    seq_len=112,
    slow_period=34,
    preferred_interval=4,
    alt_interval=7,
    wrong_intervals=(3, 6, 10),
    noise_std=0.025,
    distractors_train=1,
    distractors_test=3,
    tags=("relation", "role_completion", "ternary"),
)

SUITE_TASK_SPECS: "OrderedDict[str, SuiteTaskSpec]" = OrderedDict(
    (
        (LOCAL_MOTIF_CONTROL_SPEC.name, LOCAL_MOTIF_CONTROL_SPEC),
        (PHASE_CONTEXT_SPEC.name, PHASE_CONTEXT_SPEC),
        (INTERVAL_XOR_SPEC.name, INTERVAL_XOR_SPEC),
        (ASYNC_BINDING_SPEC.name, ASYNC_BINDING_SPEC),
        (INVERSE_RELATION_SPEC.name, INVERSE_RELATION_SPEC),
        (ROLE_COMPLETION_SPEC.name, ROLE_COMPLETION_SPEC),
    )
)
DEFAULT_TASK_SPECS = tuple(SUITE_TASK_SPECS.values())


def _torch_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_codebook(size: int, dim: int, seed: int) -> Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    codebook = torch.randn(size, dim, generator=generator, dtype=torch.float32)
    return codebook / codebook.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)


def _phase_masks(seq_len: int, slow_period: int, phase_width: float, phase_offset: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    steps = torch.arange(seq_len, dtype=torch.float32)
    phase = ((2.0 * math.pi) * steps / float(slow_period)) + phase_offset
    sin = torch.sin(phase)
    cos = torch.cos(phase)
    threshold = math.cos(phase_width)
    preferred = cos > threshold
    anti = cos < -threshold
    return sin, cos, preferred, anti


def _valid_starts(mask: Tensor, width: int) -> list[int]:
    starts: list[int] = []
    limit = int(mask.shape[0]) - width
    for step in range(max(0, limit)):
        if bool(mask[step]) and bool(mask[min(mask.shape[0] - 1, step + width)]):
            starts.append(step)
    return starts


def _pick_start(
    rng: random.Random,
    mask: Tensor,
    interval: int,
    seq_len: int,
    lower: int,
    upper: int,
) -> int:
    lower = max(0, lower)
    upper = min(seq_len - interval - 2, upper)
    candidates = [step for step in _valid_starts(mask, interval) if lower <= step <= upper]
    if candidates:
        return rng.choice(candidates)
    if upper <= lower:
        return max(0, min(seq_len - interval - 2, lower))
    return rng.randrange(lower, upper + 1)


def _emit_vector(x_row: Tensor, step: int, vector: Tensor, amplitude: float = 1.0) -> None:
    start = max(0, min(x_row.shape[0] - 1, step))
    width = int(vector.shape[0])
    x_row[start, :width] += amplitude * vector


def _emit_span(x_row: Tensor, start: int, dims: slice, values: Tensor, decay: float = 0.7) -> None:
    if start >= x_row.shape[0]:
        return
    x_row[start, dims] += values
    if start + 1 < x_row.shape[0]:
        x_row[start + 1, dims] += decay * values


def _to_device(payload: dict[str, Tensor], device: str) -> dict[str, Tensor]:
    return {key: value.to(device) for key, value in payload.items()}


def generate_local_motif_control_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = spec.noise_std * torch.randn(n_samples, spec.seq_len, spec.input_dim, generator=generator, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train
    packet_a = torch.tensor([1.0, 0.25], dtype=torch.float32)
    packet_b = torch.tensor([0.25, 1.0], dtype=torch.float32)

    for idx in range(n_samples):
        focus_channel = rng.randrange(2)
        label = float(rng.choice([0, 1]))
        y[idx] = label
        context[idx, 0] = float(focus_channel)
        context[idx, 1] = float(1 - focus_channel)
        context[idx, 2] = float(split_name == "test")
        context[idx, 3] = 0.0

        pos_dims = slice(focus_channel * 2, (focus_channel * 2) + 2)
        neg_dims = slice((1 - focus_channel) * 2, ((1 - focus_channel) * 2) + 2)
        target_packet = packet_a if label > 0.5 else packet_b
        start = rng.randrange(6, spec.seq_len - 6)
        _emit_span(x[idx], start, pos_dims, target_packet, decay=0.9)
        _emit_span(x[idx], start + 2, pos_dims, 0.8 * target_packet, decay=0.7)

        weak_packet = packet_b if label > 0.5 else packet_a
        weak_start = rng.randrange(6, spec.seq_len - 6)
        _emit_span(x[idx], weak_start, neg_dims, 0.35 * weak_packet, decay=0.6)

        for _ in range(distractors):
            nuisance_dims = pos_dims if rng.random() < 0.5 else neg_dims
            nuisance_packet = packet_a if rng.random() < 0.5 else packet_b
            nuisance_step = rng.randrange(4, spec.seq_len - 4)
            _emit_span(x[idx], nuisance_step, nuisance_dims, 0.2 * nuisance_packet, decay=0.5)

    return _to_device({"x": x, "context": context, "y": y}, device)


def generate_phase_context_binding_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train
    noise_scale = spec.noise_std * (1.35 if split_name == "test" else 1.0)

    for idx in range(n_samples):
        target_family = rng.randrange(2)
        preferred_window = rng.randrange(2)
        label = float(rng.choice([0, 1]))
        phase_offset = rng.random() * 2.0 * math.pi
        slow_sin, slow_cos, preferred_mask, anti_mask = _phase_masks(spec.seq_len, spec.slow_period, spec.phase_width, phase_offset)
        good_mask = preferred_mask if preferred_window == 0 else anti_mask
        bad_mask = anti_mask if preferred_window == 0 else preferred_mask

        context[idx, target_family] = 1.0
        context[idx, 2] = float(preferred_window)
        context[idx, 3] = float(split_name == "test")
        y[idx] = label

        x[idx, :, 6] = slow_sin
        x[idx, :, 7] = slow_cos

        if label > 0.5:
            interval = spec.preferred_interval
            amplitude = 0.85
            phase_mask = good_mask
        else:
            violation = rng.choice(["interval", "phase", "amplitude"])
            interval = spec.preferred_interval if violation != "interval" else rng.choice(spec.wrong_intervals)
            amplitude = 0.85 if violation != "amplitude" else rng.choice([0.30, 1.35])
            phase_mask = good_mask if violation != "phase" else bad_mask

        start = _pick_start(rng, phase_mask, interval, spec.seq_len, 6, spec.seq_len - interval - 10)
        x[idx, start, target_family] += amplitude
        x[idx, start + interval, target_family] += amplitude

        for _ in range(distractors):
            d_channel = rng.randrange(2, 6)
            d_interval = rng.choice((spec.preferred_interval, *spec.wrong_intervals))
            d_mask = good_mask if rng.random() < 0.5 else bad_mask
            d_start = _pick_start(rng, d_mask, d_interval, spec.seq_len, 4, spec.seq_len - d_interval - 6)
            d_amp = rng.choice([0.25, 0.45, 0.65])
            x[idx, d_start, d_channel] += d_amp
            x[idx, d_start + d_interval, d_channel] += d_amp

        x[idx] += noise_scale * torch.randn(spec.seq_len, spec.input_dim, generator=generator)

    return _to_device({"x": x, "context": context, "y": y}, device)


def generate_interval_xor_binding_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train
    fast_intervals = (spec.preferred_interval, spec.alt_interval)
    slow_intervals = (9, 13)

    for idx in range(n_samples):
        fast_class = rng.randrange(2)
        slow_class = rng.randrange(2)
        label = float((fast_class + slow_class) % 2)
        mapping_flip = rng.randrange(2)
        x[idx, :, 6] = torch.sin(torch.linspace(0.0, 2.0 * math.pi, spec.seq_len))
        x[idx, :, 7] = torch.cos(torch.linspace(0.0, 2.0 * math.pi, spec.seq_len))
        context[idx, 0] = float(mapping_flip)
        context[idx, 1] = float(split_name == "test")
        context[idx, 2] = float(fast_class)
        context[idx, 3] = float(slow_class)
        y[idx] = label

        fast_channel = 0 if mapping_flip == 0 else 2
        slow_channel = 1 if mapping_flip == 0 else 3
        fast_interval = fast_intervals[fast_class]
        slow_interval = slow_intervals[slow_class]
        fast_start = rng.randrange(6, (spec.seq_len // 2) - fast_interval - 4)
        slow_start = rng.randrange((spec.seq_len // 2) - 4, spec.seq_len - slow_interval - 8)
        x[idx, fast_start, fast_channel] += 0.85
        x[idx, fast_start + fast_interval, fast_channel] += 0.85
        x[idx, slow_start, slow_channel] += 0.85
        x[idx, slow_start + slow_interval, slow_channel] += 0.85

        for _ in range(distractors):
            d_channel = rng.randrange(4, 6)
            d_interval = rng.choice((2, 4, 6, 8, 10, 12))
            d_start = rng.randrange(4, spec.seq_len - d_interval - 4)
            d_amp = rng.choice([0.3, 0.5, 0.7])
            x[idx, d_start, d_channel] += d_amp
            x[idx, d_start + d_interval, d_channel] += d_amp

        x[idx] += spec.noise_std * (1.25 if split_name == "test" else 1.0) * torch.randn(
            spec.seq_len,
            spec.input_dim,
            generator=generator,
        )

    return _to_device({"x": x, "context": context, "y": y}, device)


def generate_async_multimodal_binding_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    codebook = _make_codebook(spec.num_entities, 2, seed=77)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train

    for idx in range(n_samples):
        lead_modality = rng.randrange(2)
        preferred_window = rng.randrange(2)
        same_object = float(rng.choice([0, 1]))
        object_a = rng.randrange(spec.num_entities)
        object_b = object_a if same_object > 0.5 else rng.choice([j for j in range(spec.num_entities) if j != object_a])
        gap = rng.choice([14, 18, 24])
        phase_offset = rng.random() * 2.0 * math.pi
        slow_sin, slow_cos, preferred_mask, anti_mask = _phase_masks(spec.seq_len, spec.slow_period, spec.phase_width, phase_offset)
        good_mask = preferred_mask if preferred_window == 0 else anti_mask
        base_start = _pick_start(rng, good_mask, gap, spec.seq_len, 8, spec.seq_len - gap - 10)
        a_time = base_start if lead_modality == 0 else base_start + gap
        b_time = base_start + gap if lead_modality == 0 else base_start

        context[idx, 0] = float(lead_modality)
        context[idx, 1] = float(preferred_window)
        context[idx, 2] = float(gap > 16)
        context[idx, 3] = float(split_name == "test")
        y[idx] = same_object

        x[idx, :, 6] = slow_sin
        x[idx, :, 7] = slow_cos
        _emit_span(x[idx], a_time, slice(0, 2), codebook[object_a], decay=0.9)
        _emit_span(x[idx], b_time, slice(2, 4), codebook[object_b], decay=0.9)

        for _ in range(distractors):
            nuisance_obj = rng.randrange(spec.num_entities)
            nuisance_modality = rng.randrange(2)
            nuisance_dims = slice(0, 2) if nuisance_modality == 0 else slice(2, 4)
            nuisance_step = rng.randrange(4, spec.seq_len - 4)
            nuisance_amp = 0.35 if split_name != "test" else 0.45
            _emit_span(x[idx], nuisance_step, nuisance_dims, nuisance_amp * codebook[nuisance_obj], decay=0.75)

        x[idx] += spec.noise_std * (1.3 if split_name == "test" else 1.0) * torch.randn(
            spec.seq_len,
            spec.input_dim,
            generator=generator,
        )

    return _to_device({"x": x, "context": context, "y": y}, device)


def generate_inverse_relation_completion_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    entity_codes = _make_codebook(spec.num_entities, 3, seed=131)
    role_codes = torch.eye(3, dtype=torch.float32)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train

    for idx in range(n_samples):
        entities = rng.sample(range(spec.num_entities), 4 + distractors)
        pair_a = (entities[0], entities[1])
        pair_b = (entities[2], entities[3])
        target_late = rng.randrange(2)
        reverse_query = rng.randrange(2)
        label = float(rng.choice([0, 1]))
        phase_offset = rng.random() * 2.0 * math.pi
        slow_sin, slow_cos, _, _ = _phase_masks(spec.seq_len, spec.slow_period, spec.phase_width, phase_offset)
        x[idx, :, 6] = slow_sin
        x[idx, :, 7] = slow_cos
        context[idx, 0] = float(target_late)
        context[idx, 1] = float(reverse_query)
        context[idx, 2] = float(split_name == "test")
        context[idx, 3] = float(distractors)
        y[idx] = label

        early_start = 10
        late_start = 42
        for relation_index, pair in enumerate((pair_a, pair_b)):
            start = early_start if relation_index == 0 else late_start
            _emit_span(x[idx], start, slice(0, 3), entity_codes[pair[0]])
            _emit_span(x[idx], start, slice(3, 6), role_codes[0])
            _emit_span(x[idx], start + spec.preferred_interval, slice(0, 3), entity_codes[pair[1]])
            _emit_span(x[idx], start + spec.preferred_interval, slice(3, 6), role_codes[1])

        target_pair = pair_b if target_late else pair_a
        known_entity = target_pair[1] if reverse_query else target_pair[0]
        correct_entity = target_pair[0] if reverse_query else target_pair[1]
        wrong_pool = [entity for entity in entities if entity not in {known_entity, correct_entity}]
        candidate_entity = correct_entity if label > 0.5 else rng.choice(wrong_pool)

        query_start = 76
        known_role = 1 if reverse_query else 0
        _emit_span(x[idx], query_start, slice(0, 3), entity_codes[known_entity], decay=0.8)
        _emit_span(x[idx], query_start, slice(3, 6), role_codes[known_role], decay=0.8)
        _emit_span(x[idx], query_start + spec.alt_interval, slice(0, 3), entity_codes[candidate_entity], decay=0.8)
        _emit_span(x[idx], query_start + spec.alt_interval, slice(3, 6), role_codes[2], decay=0.8)

        for distractor_idx in range(distractors):
            d_src = entities[4 + distractor_idx - 1] if 4 + distractor_idx - 1 < len(entities) else rng.randrange(spec.num_entities)
            d_dst = rng.choice([entity for entity in range(spec.num_entities) if entity != d_src])
            d_start = rng.randrange(18, 68)
            _emit_span(x[idx], d_start, slice(0, 3), 0.6 * entity_codes[d_src], decay=0.7)
            _emit_span(x[idx], d_start, slice(3, 6), 0.6 * role_codes[0], decay=0.7)
            _emit_span(x[idx], d_start + rng.choice(spec.wrong_intervals), slice(0, 3), 0.6 * entity_codes[d_dst], decay=0.7)
            _emit_span(x[idx], d_start + rng.choice(spec.wrong_intervals), slice(3, 6), 0.6 * role_codes[1], decay=0.7)

        x[idx] += spec.noise_std * (1.25 if split_name == "test" else 1.0) * torch.randn(
            spec.seq_len,
            spec.input_dim,
            generator=generator,
        )

    return _to_device({"x": x, "context": context, "y": y}, device)


def generate_relational_role_completion_split(
    n_samples: int,
    seed: int,
    spec: SuiteTaskSpec,
    split_name: str,
    device: str = "cpu",
) -> dict[str, Tensor]:
    rng = random.Random(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.zeros(n_samples, spec.seq_len, spec.input_dim, dtype=torch.float32)
    context = torch.zeros(n_samples, spec.context_dim, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    entity_codes = _make_codebook(spec.num_entities, 3, seed=181)
    role_codes = torch.eye(3, dtype=torch.float32)
    distractors = spec.distractors_test if split_name == "test" else spec.distractors_train

    for idx in range(n_samples):
        relation_a = rng.sample(range(spec.num_entities), 3)
        remaining = [entity for entity in range(spec.num_entities) if entity not in relation_a]
        relation_b = rng.sample(remaining, 3)
        target_late = rng.randrange(2)
        missing_role = rng.randrange(3)
        label = float(rng.choice([0, 1]))
        y[idx] = label

        context[idx, 0] = float(target_late)
        context[idx, 1 + missing_role] = 1.0
        phase_offset = rng.random() * 2.0 * math.pi
        slow_sin, slow_cos, _, _ = _phase_masks(spec.seq_len, spec.slow_period, spec.phase_width, phase_offset)
        x[idx, :, 6] = slow_sin
        x[idx, :, 7] = slow_cos

        base_steps = (10, 42)
        for relation_index, relation in enumerate((relation_a, relation_b)):
            start = base_steps[relation_index]
            for role_index, entity_id in enumerate(relation):
                step = start + (role_index * spec.preferred_interval)
                _emit_span(x[idx], step, slice(0, 3), entity_codes[entity_id], decay=0.8)
                _emit_span(x[idx], step, slice(3, 6), role_codes[role_index], decay=0.8)

        target_relation = relation_b if target_late else relation_a
        correct_candidate = target_relation[missing_role]
        known_roles = [role for role in range(3) if role != missing_role]
        wrong_pool = [entity for entity in range(spec.num_entities) if entity not in target_relation]
        candidate = correct_candidate if label > 0.5 else rng.choice(wrong_pool)

        query_start = 76
        for offset_index, role_index in enumerate(known_roles):
            step = query_start + (offset_index * spec.preferred_interval)
            _emit_span(x[idx], step, slice(0, 3), entity_codes[target_relation[role_index]], decay=0.8)
            _emit_span(x[idx], step, slice(3, 6), role_codes[role_index], decay=0.8)
        candidate_step = query_start + (len(known_roles) * spec.preferred_interval)
        _emit_span(x[idx], candidate_step, slice(0, 3), entity_codes[candidate], decay=0.8)
        _emit_span(x[idx], candidate_step, slice(3, 6), role_codes[missing_role], decay=0.8)

        for distractor_idx in range(distractors):
            pool = [entity for entity in range(spec.num_entities) if entity not in target_relation]
            nuisance_triplet = rng.sample(pool, 3)
            d_start = rng.randrange(18, 70)
            for role_index, entity_id in enumerate(nuisance_triplet):
                step = d_start + (role_index * rng.choice(spec.wrong_intervals))
                if step < spec.seq_len:
                    _emit_span(x[idx], step, slice(0, 3), 0.55 * entity_codes[entity_id], decay=0.65)
                    _emit_span(x[idx], step, slice(3, 6), 0.55 * role_codes[role_index], decay=0.65)

        x[idx] += spec.noise_std * (1.25 if split_name == "test" else 1.0) * torch.randn(
            spec.seq_len,
            spec.input_dim,
            generator=generator,
        )

    return _to_device({"x": x, "context": context, "y": y}, device)


TaskGenerator = Callable[[int, int, SuiteTaskSpec, str, str], dict[str, Tensor]]

TASK_GENERATORS: dict[str, TaskGenerator] = {
    LOCAL_MOTIF_CONTROL_SPEC.name: generate_local_motif_control_split,
    PHASE_CONTEXT_SPEC.name: generate_phase_context_binding_split,
    INTERVAL_XOR_SPEC.name: generate_interval_xor_binding_split,
    ASYNC_BINDING_SPEC.name: generate_async_multimodal_binding_split,
    INVERSE_RELATION_SPEC.name: generate_inverse_relation_completion_split,
    ROLE_COMPLETION_SPEC.name: generate_relational_role_completion_split,
}


def prepare_task(task_root: Path, spec: SuiteTaskSpec) -> dict[str, Any]:
    task_root.mkdir(parents=True, exist_ok=True)
    splits_dir = task_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_specs = {
        "train": (spec.train_size, spec.train_seed),
        "val": (spec.val_size, spec.val_seed),
        "test": (spec.test_size, spec.test_seed),
    }
    manifest: dict[str, Any] = {
        "spec": asdict(spec),
        "splits": {},
        "leak_policy": {
            "rule": "Train only on train split; use val for selection and test for held-out reporting.",
            "train_seed": spec.train_seed,
            "val_seed": spec.val_seed,
            "test_seed": spec.test_seed,
        },
    }

    generator = TASK_GENERATORS[spec.name]
    for split_name, (size, seed) in split_specs.items():
        payload = generator(size, seed, spec, split_name, "cpu")
        split_path = splits_dir / f"{split_name}.pt"
        torch.save(payload, split_path)
        manifest["splits"][split_name] = {
            "path": str(split_path),
            "sha256": _torch_sha256(split_path),
            "size": size,
            "seed": seed,
        }

    manifest_path = task_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def get_task_specs() -> dict[str, SuiteTaskSpec]:
    return OrderedDict(SUITE_TASK_SPECS)


def materialize_suite(root: Path, specs: tuple[SuiteTaskSpec, ...] = DEFAULT_TASK_SPECS) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    task_entries: list[dict[str, Any]] = []
    for spec in specs:
        task_root = data_root / spec.name
        manifest = prepare_task(task_root, spec)
        manifest_path = task_root / "manifest.json"
        task_entries.append(
            {
                "task": spec.name,
                "task_root": str(task_root),
                "manifest_path": str(manifest_path),
                "manifest_sha256": _torch_sha256(manifest_path),
                "family": spec.family,
                "tags": list(spec.tags),
                "description": spec.description,
                "spec": manifest["spec"],
            }
        )

    suite_manifest = {
        "suite_name": "resonant_moonshot_suite_v2",
        "tasks": task_entries,
    }
    (root / "suite_manifest.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
    return suite_manifest


def prepare_suite(output_dir: Path) -> dict[str, Any]:
    return materialize_suite(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\benchmark_suite",
    )
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.prepare:
        manifest = materialize_suite(output_dir)
        print(json.dumps(manifest, indent=2))
        return
    suite_manifest = output_dir / "suite_manifest.json"
    if not suite_manifest.exists():
        raise SystemExit("Suite manifest not found. Run with --prepare first.")
    print(suite_manifest.read_text(encoding="utf-8"))


SUITE_TASKS = SUITE_TASK_SPECS
TASK_SPECS = SUITE_TASK_SPECS
SUITE_INPUT_DIM = DEFAULT_TASK_SPECS[0].input_dim
SUITE_CONTEXT_DIM = DEFAULT_TASK_SPECS[0].context_dim


if __name__ == "__main__":
    main()
