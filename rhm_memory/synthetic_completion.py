from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CompletionTaskConfig:
    num_entities: int = 8
    num_relations: int = 5
    seq_len: int = 6
    num_writes: int = 4
    noise_std: float = 0.02


def feature_sizes(config: CompletionTaskConfig) -> tuple[int, int]:
    input_size = (config.num_entities * 2) + config.num_relations + 3
    context_size = (config.num_entities * 3) + config.num_relations + 5
    return input_size, context_size


def _one_hot(index: int, size: int) -> Tensor:
    out = torch.zeros(size, dtype=torch.float32)
    out[index] = 1.0
    return out


def _phase_features(position: int, seq_len: int) -> tuple[float, float]:
    phase = (2.0 * math.pi * position) / float(max(seq_len, 1))
    return math.sin(phase), math.cos(phase)


def generate_completion_split(
    n_samples: int,
    *,
    config: CompletionTaskConfig | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    config = config or CompletionTaskConfig()
    input_size, context_size = feature_sizes(config)
    rng = random.Random(seed)

    x = torch.zeros(n_samples, config.seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)

    subj_slice = slice(0, config.num_entities)
    rel_slice = slice(subj_slice.stop, subj_slice.stop + config.num_relations)
    obj_slice = slice(rel_slice.stop, rel_slice.stop + config.num_entities)
    control_slice = slice(obj_slice.stop, obj_slice.stop + 3)

    ctx_subj = slice(0, config.num_entities)
    ctx_rel = slice(ctx_subj.stop, ctx_subj.stop + config.num_relations)
    ctx_obj = slice(ctx_rel.stop, ctx_rel.stop + config.num_entities)
    ctx_candidate = slice(ctx_obj.stop, ctx_obj.stop + config.num_entities)
    ctx_mask = slice(ctx_candidate.stop, ctx_candidate.stop + 3)
    ctx_phase = slice(ctx_mask.stop, ctx_mask.stop + 2)

    for index in range(n_samples):
        used_subject_relation: set[tuple[int, int]] = set()
        used_relation_object: set[tuple[int, int]] = set()
        writes: list[tuple[int, int, int]] = []
        while len(writes) < config.num_writes:
            subject = rng.randrange(config.num_entities)
            relation = rng.randrange(config.num_relations)
            obj = rng.randrange(config.num_entities)
            if subject == obj:
                continue
            if (subject, relation) in used_subject_relation:
                continue
            if (relation, obj) in used_relation_object:
                continue
            used_subject_relation.add((subject, relation))
            used_relation_object.add((relation, obj))
            writes.append((subject, relation, obj))

        positions = list(range(config.seq_len))
        rng.shuffle(positions)
        positions = sorted(positions[: config.num_writes])

        for write_position, (subject, relation, obj) in zip(positions, writes, strict=True):
            x[index, write_position, subj_slice] = _one_hot(subject, config.num_entities)
            x[index, write_position, rel_slice] = _one_hot(relation, config.num_relations)
            x[index, write_position, obj_slice] = _one_hot(obj, config.num_entities)
            phase_sin, phase_cos = _phase_features(write_position, config.seq_len)
            x[index, write_position, control_slice] = torch.tensor([1.0, phase_sin, phase_cos], dtype=torch.float32)

        target_idx = rng.randrange(config.num_writes)
        target_subject, target_relation, target_object = writes[target_idx]
        query_position = positions[target_idx]
        phase_sin, phase_cos = _phase_features(query_position, config.seq_len)

        missing_subject = bool(rng.randrange(2))
        label = float(rng.randrange(2))
        y[index] = label

        if missing_subject:
            true_candidate = target_subject
            known_entity = target_object
        else:
            true_candidate = target_object
            known_entity = target_subject

        if label > 0.5:
            candidate = true_candidate
        else:
            candidate = rng.randrange(config.num_entities)
            while candidate == true_candidate:
                candidate = rng.randrange(config.num_entities)

        if missing_subject:
            context[index, ctx_rel] = _one_hot(target_relation, config.num_relations)
            context[index, ctx_obj] = _one_hot(known_entity, config.num_entities)
            context[index, ctx_candidate] = _one_hot(candidate, config.num_entities)
            context[index, ctx_mask] = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
        else:
            context[index, ctx_subj] = _one_hot(known_entity, config.num_entities)
            context[index, ctx_rel] = _one_hot(target_relation, config.num_relations)
            context[index, ctx_candidate] = _one_hot(candidate, config.num_entities)
            context[index, ctx_mask] = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        context[index, ctx_phase] = torch.tensor([phase_sin, phase_cos], dtype=torch.float32)

        x[index] = x[index] + (config.noise_std * torch.randn_like(x[index]))

    return x.to(device), context.to(device), y.to(device)
