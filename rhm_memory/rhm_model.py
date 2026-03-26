from __future__ import annotations

import math
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn


VALID_VARIANTS: Final[set[str]] = {
    "conservative",
    "local-mutation",
    "structural-mutation",
    "contrarian",
    "synthesis",
}


class ResonantHypergraphMemoryModel(nn.Module):
    """
    Small writable hypergraph memory with:
    - k-ary relation cells via role-conditioned slot keys
    - resonant working bands
    - phase-ported read/write control
    - masked-port completion readout

    The constructor is intentionally stable for benchmark integration. The
    forward contract is always ``model(x, context)``.
    """

    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int = 48,
        num_cells: int = 16,
        num_bands: int = 3,
        arity: int = 3,
        port_dim: int = 16,
        variant: str = "synthesis",
    ) -> None:
        super().__init__()
        if variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported RHM variant: {variant}")
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        if context_size <= 0:
            raise ValueError("context_size must be positive")
        if hidden_size <= 0 or num_cells <= 0 or num_bands <= 0 or arity <= 0 or port_dim <= 0:
            raise ValueError("hidden_size, num_cells, num_bands, arity, and port_dim must be positive")

        self.input_size = input_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.num_cells = num_cells
        self.num_bands = num_bands
        self.arity = arity
        self.port_dim = port_dim
        self.variant = variant

        self.input_proj = nn.Linear(input_size, hidden_size)
        self.context_proj = nn.Linear(context_size, hidden_size)
        self.write_role_proj = nn.Linear(hidden_size, arity * port_dim)
        self.query_role_proj = nn.Linear(hidden_size, arity * port_dim)
        self.write_key_proj = nn.Linear(hidden_size, port_dim)
        self.query_key_proj = nn.Linear(hidden_size, port_dim)

        self.write_gate_proj = nn.Linear(hidden_size * 2, 1)
        self.band_gate_proj = nn.Linear(hidden_size * 2, num_bands)
        self.band_candidate_proj = nn.Linear(hidden_size * 2, num_bands * hidden_size)
        self.phase_target_proj = nn.Linear(hidden_size * 2, num_bands)
        self.query_phase_proj = nn.Linear(hidden_size * 2, num_bands)
        self.band_read_proj = nn.Linear(hidden_size, num_bands)
        self.memory_match_proj = nn.Linear(hidden_size * 2, hidden_size)

        self.write_value_proj = nn.Linear(hidden_size * 3, hidden_size)
        self.query_seed_proj = nn.Linear(context_size, hidden_size)
        self.candidate_proj = nn.Linear(context_size, hidden_size)
        self.mask_proj = nn.Linear(context_size, arity)

        self.slot_role_keys = nn.Parameter(torch.randn(num_cells, arity, port_dim) * 0.15)
        self.slot_keys = nn.Parameter(torch.randn(num_cells, port_dim) * 0.15)
        self.slot_phase_keys = nn.Parameter(torch.randn(num_cells, num_bands) * 0.10)
        self.band_frequency = nn.Parameter(torch.linspace(0.25, 1.10, num_bands))
        self.phase_bias = nn.Parameter(torch.zeros(num_bands))
        self.memory_decay_logit = nn.Parameter(torch.tensor(1.2))
        self.band_decay_logit = nn.Parameter(torch.zeros(num_bands))

        summary_dim = (hidden_size * 3) + arity + 2
        self.readout_proj = nn.Linear(summary_dim, hidden_size)
        self.logit_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def _variant_flags(self) -> tuple[bool, bool, bool]:
        use_bands = self.variant in {"local-mutation", "contrarian", "synthesis"}
        use_factorized_cells = self.variant in {"structural-mutation", "synthesis"}
        use_phase_ports = self.variant in {"contrarian", "synthesis"}
        return use_bands, use_factorized_cells, use_phase_ports

    def _slot_scores(self, ports: Tensor, flat_key: Tensor, *, factorized: bool) -> Tensor:
        if factorized:
            scores = torch.einsum("bap,sap->bs", ports, self.slot_role_keys)
            return scores / math.sqrt(self.port_dim)
        scores = torch.einsum("bp,sp->bs", flat_key, self.slot_keys)
        return scores / math.sqrt(self.port_dim)

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        batch_size, seq_len, _ = x.shape
        use_bands, use_factorized_cells, use_phase_ports = self._variant_flags()

        context_state = torch.tanh(self.context_proj(context))
        memory = x.new_zeros(batch_size, self.num_cells, self.hidden_size)
        bands = x.new_zeros(batch_size, self.num_bands, self.hidden_size)
        phase = self.phase_bias.unsqueeze(0).expand(batch_size, -1)
        event_total = x.new_zeros(batch_size)
        active_total = x.new_zeros(batch_size)

        memory_decay = 0.78 + (0.18 * torch.sigmoid(self.memory_decay_logit))
        band_decay = 0.50 + (0.35 * torch.sigmoid(self.band_decay_logit))

        for step in range(seq_len):
            step_state = torch.tanh(self.input_proj(x[:, step]))
            fusion = torch.cat([step_state, context_state], dim=-1)
            phase_target = self.phase_target_proj(fusion)
            phase = phase + self.band_frequency.unsqueeze(0) + (0.15 * torch.tanh(phase_target))

            if use_bands:
                if use_phase_ports:
                    phase_alignment = F.relu(torch.cos(phase - phase_target))
                else:
                    phase_alignment = torch.ones_like(phase)
                band_gate = torch.sigmoid(self.band_gate_proj(fusion))
                band_candidate = torch.tanh(
                    self.band_candidate_proj(fusion).view(batch_size, self.num_bands, self.hidden_size)
                )
                bands = (band_decay.view(1, self.num_bands, 1) * bands) + (
                    (band_gate * phase_alignment).unsqueeze(-1) * band_candidate
                )
                band_summary = (bands * phase_alignment.unsqueeze(-1)).mean(dim=1)
            else:
                phase_alignment = torch.ones_like(phase)
                band_summary = x.new_zeros(batch_size, self.hidden_size)

            write_seed = step_state + (0.35 * band_summary) + (0.15 * context_state)
            write_ports = self.write_role_proj(write_seed).view(batch_size, self.arity, self.port_dim)
            write_key = self.write_key_proj(write_seed)
            slot_scores = self._slot_scores(write_ports, write_key, factorized=use_factorized_cells)
            if use_phase_ports:
                slot_scores = slot_scores + torch.einsum("bn,sn->bs", phase_alignment, self.slot_phase_keys)
            slot_attention = F.softmax(slot_scores, dim=-1)

            write_gate_input = torch.cat([write_seed, band_summary if use_bands else context_state], dim=-1)
            write_gate = torch.sigmoid(self.write_gate_proj(write_gate_input)).squeeze(-1)
            write_strength = write_gate * (phase_alignment.mean(dim=-1) if use_phase_ports else 1.0)

            write_value = torch.tanh(self.write_value_proj(torch.cat([step_state, band_summary, context_state], dim=-1)))
            memory_update = write_strength.unsqueeze(-1).unsqueeze(-1) * slot_attention.unsqueeze(-1) * write_value.unsqueeze(1)
            step_residual = 0.05 * slot_attention.unsqueeze(-1) * step_state.unsqueeze(1)
            memory = torch.tanh((memory_decay * memory) + memory_update + step_residual)

            event_total = event_total + write_strength
            active_total = active_total + (slot_attention.max(dim=-1).values > (1.5 / self.num_cells)).float()

        query_seed = torch.tanh(self.query_seed_proj(context) + (0.25 * context_state))
        role_mask = torch.sigmoid(self.mask_proj(context))
        query_ports = self.query_role_proj(query_seed).view(batch_size, self.arity, self.port_dim)
        query_key = self.query_key_proj(query_seed)

        if use_factorized_cells:
            role_scores = torch.einsum("bap,sap->bsa", query_ports, self.slot_role_keys) / math.sqrt(self.port_dim)
            read_scores = (role_scores * role_mask.unsqueeze(1)).sum(dim=-1)
        else:
            read_scores = self._slot_scores(query_ports, query_key, factorized=False)

        if use_bands:
            band_weights = torch.softmax(self.band_read_proj(query_seed), dim=-1)
            band_context = torch.einsum("bn,bnh->bh", band_weights, bands)
        else:
            band_context = x.new_zeros(batch_size, self.hidden_size)

        if use_phase_ports:
            query_phase = self.query_phase_proj(torch.cat([query_seed, context_state], dim=-1))
            phase_gain = F.relu(torch.cos(phase - query_phase))
            read_scores = read_scores + torch.einsum("bn,sn->bs", phase_gain, self.slot_phase_keys)
        else:
            phase_gain = torch.ones_like(phase)

        read_scores = read_scores + (
            0.15
            * torch.einsum(
                "bsh,bh->bs",
                memory,
                torch.tanh(self.memory_match_proj(torch.cat([band_context, query_seed], dim=-1))),
            )
            / math.sqrt(self.hidden_size)
        )
        read_attention = F.softmax(read_scores, dim=-1)
        read_value = torch.einsum("bs,bsh->bh", read_attention, memory)

        candidate_state = torch.tanh(self.candidate_proj(context))
        completion_state = read_value * candidate_state
        summary = torch.cat(
            [
                read_value,
                band_context,
                completion_state,
                role_mask,
                phase_gain.mean(dim=-1, keepdim=True),
                event_total.div(float(max(seq_len, 1))).unsqueeze(-1),
            ],
            dim=-1,
        )
        logits = self.logit_head(torch.tanh(self.readout_proj(summary))).squeeze(-1)

        return {
            "logits": logits,
            "event_rate": event_total.div(float(max(seq_len, 1))).mean(),
            "active_fraction": active_total.div(float(max(seq_len, 1))).mean(),
            "mask_sparsity": (1.0 - role_mask).mean(),
        }
