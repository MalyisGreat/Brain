from __future__ import annotations

import math
import random

import torch
from torch import Tensor, nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_codebook(size: int, dim: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    codebook = torch.randn(size, dim, generator=generator)
    return codebook / (codebook.norm(dim=-1, keepdim=True) + 1e-6)


def generate_async_binding_data(
    n_samples: int,
    *,
    seq_len: int = 48,
    input_size: int = 12,
    context_size: int = 4,
    num_objects: int = 6,
    noise_std: float = 0.04,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    if input_size < 10:
        raise ValueError("async binding task expects input_size >= 10")
    if context_size < 4:
        raise ValueError("async binding task expects context_size >= 4")

    obj_codes = _make_codebook(num_objects, 4, seed=101)
    modality_a_scale = torch.tensor([1.0, 0.7, -0.3, 0.5], dtype=torch.float32)
    modality_b_scale = torch.tensor([-0.6, 0.9, 0.8, -0.2], dtype=torch.float32)

    x = noise_std * torch.randn(n_samples, seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)

    for idx in range(n_samples):
        anchor = random.randrange(num_objects)
        label = float(random.choice([0, 1]))
        partner = anchor if label > 0.5 else random.choice([j for j in range(num_objects) if j != anchor])
        y[idx] = label

        anchor_code = obj_codes[anchor]
        partner_code = obj_codes[partner]
        delay = random.randint(12, 24)
        early = random.randint(2, 6)
        late = min(seq_len - 5, early + delay)

        x[idx, early, 0:4] += anchor_code * modality_a_scale
        x[idx, early, 8] = 1.0
        x[idx, late, 4:8] += partner_code * modality_b_scale
        x[idx, late, 9] = 1.0

        distractor = random.choice([j for j in range(num_objects) if j != partner])
        d_code = obj_codes[distractor]
        d_time = random.randint(max(1, late - 5), min(seq_len - 2, late + 3))
        x[idx, d_time, 4:8] += 0.55 * d_code * modality_b_scale
        x[idx, d_time, 9] = 0.45

        phase = torch.linspace(0.0, 2.0 * math.pi, steps=seq_len)
        x[idx, :, 10] = torch.sin(phase + random.random() * math.pi)
        x[idx, :, 11] = torch.cos(phase + random.random() * math.pi)

        context[idx, 0] = 1.0
        context[idx, 1] = float(delay) / float(seq_len)
        context[idx, 2] = float(early) / float(seq_len)
        context[idx, 3] = float(late) / float(seq_len)

    return x.to(device), context.to(device), y.to(device)


def generate_role_completion_data(
    n_samples: int,
    *,
    seq_len: int = 20,
    input_size: int = 18,
    context_size: int = 18,
    num_entities: int = 8,
    num_items: int = 6,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    if input_size < 18 or context_size < 18:
        raise ValueError("role completion task expects input_size/context_size >= 18")

    entity_codes = _make_codebook(num_entities, 4, seed=202)
    item_codes = _make_codebook(num_items, 4, seed=303)
    relation_codes = _make_codebook(2, 3, seed=404)
    role_codes = _make_codebook(3, 3, seed=505)

    x = 0.03 * torch.randn(n_samples, seq_len, input_size, dtype=torch.float32)
    context = torch.zeros(n_samples, context_size, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)

    for idx in range(n_samples):
        relation_type = random.randrange(2)
        giver = random.randrange(num_entities)
        receiver = random.randrange(num_entities)
        while receiver == giver:
            receiver = random.randrange(num_entities)
        item = random.randrange(num_items)

        distract_giver = random.randrange(num_entities)
        distract_receiver = random.randrange(num_entities)
        distract_item = random.randrange(num_items)

        t0 = random.randint(1, max(1, min(4, seq_len - 4)))
        t1_low = min(max(t0 + 3, seq_len // 2), max(seq_len - 2, 1))
        t1_high = max(t1_low, seq_len - 2)
        t1 = random.randint(t1_low, t1_high)

        primary_role_summary = role_codes[0] + role_codes[1]
        distract_role_summary = role_codes[1] + role_codes[2]
        primary_event = torch.cat(
            [
                relation_codes[relation_type],
                entity_codes[giver],
                entity_codes[receiver],
                item_codes[item],
                primary_role_summary,
            ],
            dim=0,
        )
        distract_event = torch.cat(
            [
                relation_codes[1 - relation_type],
                entity_codes[distract_giver],
                entity_codes[distract_receiver],
                item_codes[distract_item],
                distract_role_summary,
            ],
            dim=0,
        )
        x[idx, t0, : primary_event.shape[0]] += primary_event
        x[idx, t1, : distract_event.shape[0]] += distract_event
        x[idx, min(seq_len - 1, t0 + 1), 15] = 1.0
        x[idx, min(seq_len - 1, t1 + 1), 16] = 1.0
        x[idx, -1, 17] = 1.0

        missing_role = random.randrange(3)
        label = float(random.choice([0, 1]))
        y[idx] = label

        if missing_role == 0:
            candidate = entity_codes[giver] if label > 0.5 else entity_codes[random.choice([j for j in range(num_entities) if j != giver])]
            known_a = entity_codes[receiver]
            known_b = item_codes[item]
        elif missing_role == 1:
            candidate = entity_codes[receiver] if label > 0.5 else entity_codes[random.choice([j for j in range(num_entities) if j != receiver])]
            known_a = entity_codes[giver]
            known_b = item_codes[item]
        else:
            candidate = item_codes[item] if label > 0.5 else item_codes[random.choice([j for j in range(num_items) if j != item])]
            known_a = entity_codes[giver]
            known_b = entity_codes[receiver]

        query = torch.cat(
            [
                relation_codes[relation_type],
                known_a,
                known_b,
                candidate,
                role_codes[missing_role],
            ],
            dim=0,
        )
        context[idx, : query.shape[0]] = query

    return x.to(device), context.to(device), y.to(device)


class GRUBinaryBaseline(nn.Module):
    def __init__(self, *, input_size: int, context_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.context_proj = nn.Linear(context_size, hidden_size)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: Tensor, context: Tensor, return_sequence_features: bool = False) -> dict[str, Tensor]:
        _, h_n = self.gru(x)
        h = h_n[-1]
        c = torch.tanh(self.context_proj(context))
        logits = self.head(torch.cat([h, c], dim=-1)).squeeze(-1)
        return {"logits": logits}


class ResonantHypergraphMemoryModel(nn.Module):
    """
    Practical Resonant Hypergraph Memory.

    The primary state is a bank of writable relation cells with role vectors,
    per-cell strength, and banded phase state.
    """

    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int = 48,
        num_entities: int = 12,
        num_relation_cells: int = 16,
        num_roles: int = 3,
        num_bands: int = 2,
        entity_decay: float = 0.92,
        cell_decay: float = 0.95,
        read_topk: int = 4,
        read_sharpness: float = 1.65,
        read_floor_fraction: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.context_size = int(context_size)
        self.hidden_size = int(hidden_size)
        self.num_entities = int(num_entities)
        self.num_relation_cells = int(num_relation_cells)
        self.num_roles = int(num_roles)
        self.num_bands = int(num_bands)
        self.entity_decay = float(entity_decay)
        self.cell_decay = float(cell_decay)
        self.read_topk = max(1, int(read_topk))
        self.read_sharpness = float(read_sharpness)
        self.read_floor_fraction = float(read_floor_fraction)

        self.input_norm = nn.LayerNorm(self.input_size)
        self.input_proj = nn.Linear(self.input_size, self.hidden_size)
        self.delta_proj = nn.Linear(self.input_size, self.hidden_size)
        self.front_mix = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.context_proj = nn.Linear(self.context_size, self.hidden_size)
        self.transport_update_gate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_reset_gate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_candidate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_memory_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.transport_memory_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.entity_router = nn.Linear(self.hidden_size, self.num_entities)
        self.entity_value = nn.Linear(self.hidden_size, self.hidden_size)
        self.entity_phase_drive = nn.Linear(self.hidden_size, self.num_bands * 2)

        self.cell_query = nn.Linear(self.hidden_size, self.hidden_size)
        self.cell_router = nn.Linear(self.hidden_size, self.num_relation_cells)
        self.role_writers = nn.ModuleList(nn.Linear(self.hidden_size, self.hidden_size) for _ in range(self.num_roles))
        self.write_gate = nn.Linear(self.hidden_size, 1)
        self.band_router = nn.Linear(self.hidden_size, self.num_bands)

        self.role_phase_templates = nn.Parameter(torch.randn(self.num_roles, self.num_bands, 2) * 0.15)
        self.cell_anchor = nn.Parameter(torch.randn(self.num_relation_cells, self.hidden_size) * 0.08)
        self.role_query_head = nn.Linear(self.hidden_size, self.num_roles * self.hidden_size)
        self.mask_head = nn.Linear(self.hidden_size, self.num_roles)
        self.candidate_head = nn.Linear(self.hidden_size, self.hidden_size)
        self.completion_state_mix = nn.Linear((self.hidden_size * 3) + self.num_roles, self.hidden_size)
        self.sequence_memory_mix = nn.Linear(self.hidden_size * 4, self.hidden_size)
        self.read_mix = nn.Linear(self.hidden_size * 5 + self.num_roles + 3, self.hidden_size)
        self.output_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, 1),
        )

    @staticmethod
    def _normalize_phase(phase: Tensor) -> Tensor:
        return phase / (phase.norm(dim=-1, keepdim=True) + 1e-6)

    def _phase_match(self, entity_phase_summary: Tensor, band_weights: Tensor) -> Tensor:
        entity_phase_summary = self._normalize_phase(entity_phase_summary)
        template = self._normalize_phase(self.role_phase_templates)
        alignment = (entity_phase_summary.unsqueeze(1) * template.unsqueeze(0)).sum(dim=-1)
        weighted = (alignment * band_weights.unsqueeze(1)).sum(dim=-1)
        return weighted.mean(dim=-1)

    def _read_from_cells(
        self,
        *,
        query: Tensor,
        phase_summary: Tensor | None,
        cell_keys: Tensor,
        cell_roles: Tensor,
        cell_usage: Tensor,
        cell_coherence: Tensor,
        cell_phase: Tensor,
        memory_read_scale: float,
    ) -> dict[str, Tensor]:
        role_queries = self.role_query_head(query).view(query.shape[0], self.num_roles, self.hidden_size)
        role_select = torch.softmax(self.mask_head(query), dim=-1)
        role_logits = (cell_roles * role_queries.unsqueeze(1)).sum(dim=-1) / math.sqrt(float(self.hidden_size))
        role_address_scores = (role_logits * role_select.unsqueeze(1)).sum(dim=-1)
        read_scores = (
            (cell_keys * query.unsqueeze(1)).sum(dim=-1)
            + (0.70 * role_address_scores)
            + (0.30 * cell_usage)
            + (0.22 * cell_coherence)
        )
        if phase_summary is not None:
            normalized_phase = self._normalize_phase(phase_summary)
            phase_scores = (cell_phase * normalized_phase.unsqueeze(1)).sum(dim=(-1, -2)) / float(max(self.num_bands, 1))
            read_scores = read_scores + (0.10 * phase_scores)
        centered_scores = (read_scores - read_scores.mean(dim=-1, keepdim=True)) * self.read_sharpness
        dense_read_attn = torch.softmax(centered_scores, dim=-1)
        topk = min(self.read_topk, int(centered_scores.shape[-1]))
        if topk < int(centered_scores.shape[-1]):
            top_scores, top_indices = torch.topk(centered_scores, k=topk, dim=-1)
            sparse_logits = torch.full_like(centered_scores, -1.0e9)
            sparse_logits.scatter_(dim=-1, index=top_indices, src=top_scores)
            sparse_read_attn = torch.softmax(sparse_logits, dim=-1)
            read_attn = (self.read_floor_fraction * dense_read_attn) + ((1.0 - self.read_floor_fraction) * sparse_read_attn)
        else:
            read_attn = dense_read_attn
        read_roles = (read_attn.unsqueeze(-1).unsqueeze(-1) * cell_roles).sum(dim=1)
        read_key = (read_attn.unsqueeze(-1) * cell_keys).sum(dim=1)
        read_usage = (read_attn * cell_usage).sum(dim=-1, keepdim=True)
        read_coherence = (read_attn * cell_coherence).sum(dim=-1, keepdim=True)
        read_focus = read_attn.max(dim=-1, keepdim=True).values

        role_match = (role_queries * read_roles).sum(dim=-1)
        candidate = torch.tanh(self.candidate_head(query))
        candidate_role_match = (candidate.unsqueeze(1) * read_roles).sum(dim=-1)
        masked_completion = (role_select * candidate_role_match).sum(dim=-1, keepdim=True)
        role_summary = (role_select.unsqueeze(-1) * read_roles).sum(dim=1)
        known_role_summary = ((1.0 - role_select).unsqueeze(-1) * read_roles).sum(dim=1) / float(max(self.num_roles - 1, 1))
        completion_state = torch.tanh(
            self.completion_state_mix(
                torch.cat([role_summary, known_role_summary, read_key, role_select], dim=-1)
            )
        )
        role_focus = role_select.max(dim=-1, keepdim=True).values
        role_address = (read_attn * role_address_scores).sum(dim=-1, keepdim=True)

        read_strength = float(memory_read_scale) * torch.clamp(0.25 + read_focus + (0.35 * read_coherence), min=0.0, max=1.75)
        if memory_read_scale <= 0.0:
            read_strength = torch.zeros_like(read_strength)
        read_roles = read_roles * read_strength.unsqueeze(-1)
        read_key = read_key * read_strength
        read_usage = read_usage * read_strength
        read_coherence = read_coherence * read_strength
        role_match = role_match * read_strength
        masked_completion = masked_completion * read_strength
        role_summary = role_summary * read_strength
        known_role_summary = known_role_summary * read_strength
        completion_state = completion_state * read_strength
        role_address = role_address * read_strength

        return {
            "read_attn": read_attn,
            "read_roles": read_roles,
            "read_key": read_key,
            "read_usage": read_usage,
            "read_coherence": read_coherence,
            "role_match": role_match,
            "masked_completion": masked_completion,
            "role_summary": role_summary,
            "known_role_summary": known_role_summary,
            "completion_state": completion_state,
            "read_strength": read_strength,
            "role_focus": role_focus,
            "role_address": role_address,
        }

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        return_sequence_features: bool = False,
        return_diagnostics: bool = False,
        memory_read_scale: float = 1.0,
    ) -> dict[str, Tensor]:
        batch_size, seq_len, _ = x.shape
        device = x.device

        entity_state = torch.zeros(batch_size, self.num_entities, self.hidden_size, device=device)
        entity_phase = torch.zeros(batch_size, self.num_entities, self.num_bands, 2, device=device)
        entity_phase[..., 0] = 1.0

        cell_keys = self.cell_anchor.unsqueeze(0).expand(batch_size, -1, -1).clone()
        cell_roles = torch.zeros(batch_size, self.num_relation_cells, self.num_roles, self.hidden_size, device=device)
        cell_usage = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_coherence = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_phase = torch.zeros(batch_size, self.num_relation_cells, self.num_bands, 2, device=device)
        cell_phase[..., 0] = 1.0

        context_bias = torch.tanh(self.context_proj(context))
        write_total = torch.zeros((), device=device)
        coherence_total = torch.zeros((), device=device)
        router_total = torch.zeros((), device=device)
        active_total = torch.zeros((), device=device)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None
        write_gate_trace: list[Tensor] | None = [] if return_diagnostics else None
        phase_match_trace: list[Tensor] | None = [] if return_diagnostics else None
        read_focus_trace: list[Tensor] | None = [] if return_diagnostics else None
        role_focus_trace: list[Tensor] | None = [] if return_diagnostics else None
        role_address_trace: list[Tensor] | None = [] if return_diagnostics else None
        active_cell_trace: list[Tensor] | None = [] if return_diagnostics else None
        novelty_trace: list[Tensor] | None = [] if return_diagnostics else None
        surprise_trace: list[Tensor] | None = [] if return_diagnostics else None
        retention_trace: list[Tensor] | None = [] if return_diagnostics else None
        stale_write_trace: list[Tensor] | None = [] if return_diagnostics else None
        previous_token = torch.zeros(batch_size, self.input_size, device=device)
        previous_memory = torch.zeros(batch_size, self.hidden_size, device=device)
        previous_transport = torch.zeros(batch_size, self.hidden_size, device=device)
        last_phase_summary = torch.zeros(batch_size, self.num_bands, 2, device=device)
        last_phase_summary[..., 0] = 1.0

        for step in range(seq_len):
            token_input = self.input_norm(x[:, step])
            delta_input = token_input - previous_token
            base_feat = torch.tanh(self.input_proj(token_input))
            delta_feat = torch.tanh(self.delta_proj(delta_input))
            pre_feat = torch.tanh(
                self.front_mix(torch.cat([base_feat, delta_feat, previous_transport], dim=-1)) + 0.35 * context_bias
            )
            transport_input = torch.cat([pre_feat, previous_transport, previous_memory], dim=-1)
            transport_update = torch.sigmoid(self.transport_update_gate(transport_input))
            transport_reset = torch.sigmoid(self.transport_reset_gate(transport_input))
            transport_candidate = torch.tanh(
                self.transport_candidate(
                    torch.cat([pre_feat, transport_reset * previous_transport, previous_memory], dim=-1)
                )
                + (0.20 * context_bias)
            )
            transport_state = (transport_update * previous_transport) + ((1.0 - transport_update) * transport_candidate)
            feat = torch.tanh(pre_feat + (0.45 * transport_state) + (0.15 * previous_memory))
            previous_token = token_input

            entity_logits = self.entity_router(feat)
            entity_attn = torch.softmax(entity_logits, dim=-1)
            entity_candidate = torch.tanh(self.entity_value(feat))
            entity_state = (self.entity_decay * entity_state) + entity_attn.unsqueeze(-1) * entity_candidate.unsqueeze(1)

            phase_drive = self.entity_phase_drive(feat).view(batch_size, self.num_bands, 2)
            entity_phase = self._normalize_phase(
                (0.90 * entity_phase) + entity_attn.unsqueeze(-1).unsqueeze(-1) * phase_drive.unsqueeze(1)
            )
            entity_phase_summary = (entity_attn.unsqueeze(-1).unsqueeze(-1) * entity_phase).sum(dim=1)

            cell_query = torch.tanh(self.cell_query(feat))
            cell_logits = (cell_keys * cell_query.unsqueeze(1)).sum(dim=-1) + self.cell_router(feat)
            cell_attn = torch.softmax(cell_logits, dim=-1)
            band_weights = torch.softmax(1.25 * self.band_router(feat), dim=-1)
            phase_match = self._phase_match(entity_phase_summary, band_weights)
            coherence = torch.sigmoid(1.25 * phase_match)
            novelty = delta_input.square().mean(dim=-1).sqrt()
            memory_surprise = 1.0 - torch.sigmoid((feat * previous_memory).sum(dim=-1) / math.sqrt(float(self.hidden_size)))

            usage_centered = cell_usage - cell_usage.mean(dim=-1, keepdim=True)
            coherence_centered = cell_coherence - cell_coherence.mean(dim=-1, keepdim=True)
            stable_score = torch.sigmoid((0.9 * usage_centered) + (0.8 * coherence_centered))
            stale_score = torch.sigmoid((-1.1 * usage_centered) - (0.7 * coherence_centered))
            retention_gate = torch.clamp(
                self.cell_decay + (0.035 * stable_score) - (0.055 * stale_score * novelty.unsqueeze(-1)),
                0.82,
                0.995,
            )

            role_payloads = torch.stack([torch.tanh(layer(feat)) for layer in self.role_writers], dim=1)
            write_gate = torch.sigmoid(
                self.write_gate(feat).squeeze(-1)
                + phase_match
                + (0.45 * novelty)
                + (0.35 * memory_surprise)
                - (0.20 * (cell_attn * stable_score).sum(dim=-1))
            )

            write_priority = cell_attn * (1.0 + (0.80 * stale_score)) * (1.0 - (0.45 * stable_score))
            write_priority = write_priority / write_priority.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
            cell_write = write_priority * write_gate.unsqueeze(-1)
            effective_write = cell_write * (0.5 + (0.5 * coherence.unsqueeze(-1)))
            write_key = torch.tanh(cell_query + (0.5 * entity_candidate))
            cell_keys = retention_gate.unsqueeze(-1) * cell_keys + effective_write.unsqueeze(-1) * write_key.unsqueeze(1)
            cell_roles = retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_roles + (
                effective_write.unsqueeze(-1).unsqueeze(-1)
                * role_payloads.unsqueeze(1)
            )
            cell_usage = retention_gate * cell_usage + cell_write
            cell_coherence = retention_gate * cell_coherence + effective_write
            cell_phase = self._normalize_phase(
                (retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_phase)
                + effective_write.unsqueeze(-1).unsqueeze(-1) * entity_phase_summary.unsqueeze(1)
            )

            read_bundle = self._read_from_cells(
                query=feat,
                phase_summary=entity_phase_summary,
                cell_keys=cell_keys,
                cell_roles=cell_roles,
                cell_usage=cell_usage,
                cell_coherence=cell_coherence,
                cell_phase=cell_phase,
                memory_read_scale=memory_read_scale,
            )
            # Refresh cells that were actually read, which lowers churn without altering the readout path.
            read_refresh = 0.10 * read_bundle["read_attn"]
            cell_usage = cell_usage + read_refresh
            cell_coherence = cell_coherence + (0.05 * read_bundle["read_attn"] * coherence.unsqueeze(-1))
            entity_summary = entity_state.mean(dim=1)
            memory_candidate = torch.tanh(
                self.sequence_memory_mix(
                    torch.cat(
                        [
                            read_bundle["read_key"],
                            read_bundle["role_summary"],
                            read_bundle["completion_state"],
                            entity_summary,
                        ],
                        dim=-1,
                    )
                )
            )
            if memory_read_scale <= 0.0:
                memory_trace = torch.zeros_like(previous_memory)
            else:
                memory_blend = torch.clamp(0.18 + (0.55 * read_bundle["read_strength"]), min=0.0, max=0.90)
                memory_trace = ((1.0 - memory_blend) * previous_memory) + (memory_blend * memory_candidate)
            memory_injection = torch.sigmoid(
                self.transport_memory_gate(torch.cat([transport_state, memory_trace], dim=-1))
            )
            transport_state = torch.tanh(
                transport_state + memory_injection * self.transport_memory_proj(memory_trace)
            )
            previous_memory = memory_trace
            previous_transport = transport_state
            active_threshold = cell_coherence.mean(dim=-1, keepdim=True) + (
                0.5 * cell_coherence.std(dim=-1, keepdim=True, unbiased=False)
            )
            active_cells = (cell_coherence > active_threshold).float()

            write_total = write_total + write_gate.mean()
            coherence_total = coherence_total + coherence.mean()
            router_total = router_total + 0.5 * (
                entity_attn.max(dim=-1).values.mean() + cell_attn.max(dim=-1).values.mean()
            )
            active_total = active_total + active_cells.mean()
            last_phase_summary = entity_phase_summary
            if sequence_features is not None:
                sequence_features.append(
                    torch.cat(
                        [
                            transport_state,
                            memory_trace,
                            read_bundle["read_usage"],
                            read_bundle["read_coherence"],
                        ],
                        dim=-1,
                    )
                )
            if return_diagnostics:
                assert write_gate_trace is not None
                assert phase_match_trace is not None
                assert read_focus_trace is not None
                assert role_focus_trace is not None
                assert role_address_trace is not None
                assert active_cell_trace is not None
                assert novelty_trace is not None
                assert surprise_trace is not None
                assert retention_trace is not None
                assert stale_write_trace is not None
                write_gate_trace.append(write_gate)
                phase_match_trace.append(phase_match)
                read_focus_trace.append(read_bundle["read_attn"].max(dim=-1).values)
                role_focus_trace.append(read_bundle["role_focus"].squeeze(-1))
                role_address_trace.append(read_bundle["role_address"].squeeze(-1))
                active_cell_trace.append(active_cells.mean(dim=-1))
                novelty_trace.append(novelty)
                surprise_trace.append(memory_surprise)
                retention_trace.append(retention_gate.mean(dim=-1))
                stale_write_trace.append((cell_write * stale_score).sum(dim=-1) / cell_write.sum(dim=-1).clamp_min(1.0e-6))

        query = torch.tanh(context_bias + (0.30 * previous_transport) + (0.20 * previous_memory))
        read_bundle = self._read_from_cells(
            query=query,
            phase_summary=last_phase_summary,
            cell_keys=cell_keys,
            cell_roles=cell_roles,
            cell_usage=cell_usage,
            cell_coherence=cell_coherence,
            cell_phase=cell_phase,
            memory_read_scale=memory_read_scale,
        )

        entity_summary = entity_state.mean(dim=1)
        combined = torch.cat(
            [
                query,
                read_bundle["read_key"],
                read_bundle["role_summary"],
                read_bundle["completion_state"],
                entity_summary,
                read_bundle["masked_completion"],
                read_bundle["role_match"],
                read_bundle["read_usage"],
                read_bundle["read_coherence"],
            ],
            dim=-1,
        )
        fused = torch.tanh(self.read_mix(combined))
        logits = self.output_head(fused).squeeze(-1)
        output = {
            "logits": logits,
            "event_rate": write_total / float(max(seq_len, 1)),
            "active_fraction": active_total / float(max(seq_len, 1)),
            "coherence": coherence_total / float(max(seq_len, 1)),
            "router_sparsity": router_total / float(max(seq_len, 1)),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        if return_diagnostics:
            assert write_gate_trace is not None
            assert phase_match_trace is not None
            assert read_focus_trace is not None
            assert role_focus_trace is not None
            assert role_address_trace is not None
            assert active_cell_trace is not None
            assert novelty_trace is not None
            assert surprise_trace is not None
            assert retention_trace is not None
            assert stale_write_trace is not None
            output["diagnostics"] = {
                "write_gate_trace": torch.stack(write_gate_trace, dim=1),
                "phase_match_trace": torch.stack(phase_match_trace, dim=1),
                "read_focus_trace": torch.stack(read_focus_trace, dim=1),
                "role_focus_trace": torch.stack(role_focus_trace, dim=1),
                "role_address_trace": torch.stack(role_address_trace, dim=1),
                "active_cell_fraction_trace": torch.stack(active_cell_trace, dim=1),
                "novelty_trace": torch.stack(novelty_trace, dim=1),
                "memory_surprise_trace": torch.stack(surprise_trace, dim=1),
                "retention_trace": torch.stack(retention_trace, dim=1),
                "stale_write_trace": torch.stack(stale_write_trace, dim=1),
                "cell_usage": cell_usage,
                "cell_coherence": cell_coherence,
            }
        return output
