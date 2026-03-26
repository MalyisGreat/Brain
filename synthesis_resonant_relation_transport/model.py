from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _position_encoding(max_seq_len: int, embed_dim: int) -> Tensor:
    position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(1, embed_dim))
    )
    encoding = torch.zeros(max_seq_len, embed_dim, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * frequencies)
    encoding[:, 1::2] = torch.cos(position * frequencies[: encoding[:, 1::2].shape[1]])
    return encoding


def _normalize_last(x: Tensor) -> Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1.0e-6)


class SynthesisByteLM(nn.Module):
    """
    Synthesis lane hybrid:
    - dense GRU transport from the GRU baseline
    - multi-timescale resonant traces plus soft routing from Hybrid RDN / POLARIS
    - writable key/value memory cells from RHM
    - homeostatic write calibration inspired by PACDR / PRDBN failure modes
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        embed_dim: int = 40,
        hidden_dim: int = 48,
        resonance_dim: int = 24,
        num_bands: int = 4,
        num_cells: int = 8,
        use_memory: bool = True,
        use_resonance: bool = True,
        use_homeostasis: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.resonance_dim = int(resonance_dim)
        self.num_bands = int(num_bands)
        self.num_cells = int(num_cells)
        self.use_memory = bool(use_memory)
        self.use_resonance = bool(use_resonance)
        self.use_homeostasis = bool(use_homeostasis)

        self.token_embed = nn.Embedding(self.vocab_size, embed_dim)
        self.register_buffer("position_encoding", _position_encoding(max_seq_len, embed_dim))
        self.input_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.05)
        self.token_proj = nn.Linear(embed_dim, hidden_dim)

        self.band_drive = nn.Linear(embed_dim + hidden_dim, num_bands * resonance_dim)
        self.band_router = nn.Linear(embed_dim + hidden_dim, num_bands)
        base_periods = torch.tensor([3.0, 5.0, 9.0, 15.0], dtype=torch.float32)
        base_periods = base_periods[:num_bands]
        if base_periods.numel() < num_bands:
            base_periods = torch.logspace(math.log10(3.0), math.log10(17.0), num_bands)
        omega_init = (2.0 * math.pi / base_periods).clamp(0.05, math.pi - 0.05)
        self.band_omega_raw = nn.Parameter(torch.atanh((omega_init / math.pi) * 1.8 - 0.9))
        self.band_radius_raw = nn.Parameter(torch.full((num_bands,), 1.8))
        self.band_phase_scale = nn.Parameter(torch.full((num_bands,), 0.8))
        self.band_phase_bias = nn.Parameter(torch.zeros(num_bands))
        self.gold_center_raw = nn.Parameter(torch.zeros(num_bands))
        self.gold_width_raw = nn.Parameter(torch.zeros(num_bands))
        self.router_gain = nn.Parameter(torch.tensor(1.25))
        self.router_bias = nn.Parameter(torch.tensor(0.0))
        self.res_to_hidden = nn.Linear(resonance_dim, hidden_dim)

        self.read_to_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim * 3, hidden_dim)
        self.fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
        )

        self.memory_decay = nn.Parameter(torch.tensor(0.94))
        self.key_init = nn.Parameter(torch.randn(num_cells, hidden_dim) * 0.04)
        self.read_query = nn.Linear(hidden_dim * 2, hidden_dim)
        self.write_query = nn.Linear(hidden_dim * 2, hidden_dim)
        self.write_key = nn.Linear(hidden_dim * 2, hidden_dim)
        self.write_value = nn.Linear(hidden_dim * 2, hidden_dim)
        self.write_gate = nn.Linear(hidden_dim * 2, 1)
        self.read_strength_gain = nn.Parameter(torch.tensor(0.75))
        self.phase_match_gain = nn.Parameter(torch.tensor(0.65))
        self.target_write_rate = 0.16
        self.homeostasis_gain = nn.Parameter(torch.tensor(1.8))

        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def _embed(self, input_ids: Tensor) -> Tensor:
        embedded = self.token_embed(input_ids.long())
        position = self.position_encoding[: input_ids.shape[1]].unsqueeze(0)
        return self.dropout(self.input_norm(embedded + position))

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("Expected input_ids shaped [batch, time].")

        x = self._embed(input_ids)
        batch_size, seq_len, _ = x.shape
        device = x.device

        hidden = x.new_zeros(batch_size, self.hidden_dim)
        read_value = x.new_zeros(batch_size, self.hidden_dim)
        memory_keys = self.key_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        memory_values = x.new_zeros(batch_size, self.num_cells, self.hidden_dim)
        memory_strength = x.new_zeros(batch_size, self.num_cells)
        memory_signature = x.new_full((batch_size, self.num_cells, self.num_bands), 1.0 / float(self.num_bands))

        resonant_real = x.new_zeros(batch_size, self.num_bands, self.resonance_dim)
        resonant_imag = x.new_zeros(batch_size, self.num_bands, self.resonance_dim)
        routed_resonance = x.new_zeros(batch_size, self.resonance_dim)
        running_write_rate = x.new_full((batch_size,), self.target_write_rate)

        omega = math.pi * torch.sigmoid(self.band_omega_raw).view(1, self.num_bands, 1)
        radius = (0.80 + 0.18 * torch.sigmoid(self.band_radius_raw)).view(1, self.num_bands, 1)
        cos_w = torch.cos(omega)
        sin_w = torch.sin(omega)
        gold_center = (0.20 + F.softplus(self.gold_center_raw)).view(1, self.num_bands)
        gold_width = (0.60 + F.softplus(self.gold_width_raw)).view(1, self.num_bands)
        memory_decay = torch.clamp(self.memory_decay, min=0.80, max=0.995)

        logits_steps: list[Tensor] = []
        hidden_steps: list[Tensor] = []
        write_rates: list[Tensor] = []
        active_fracs: list[Tensor] = []
        router_sparsities: list[Tensor] = []
        read_strengths: list[Tensor] = []

        for step in range(seq_len):
            token_embed = x[:, step]
            token_feat = self.token_proj(token_embed)

            if self.use_resonance:
                band_input = torch.cat([token_embed, hidden], dim=-1)
                drive = self.band_drive(band_input).view(batch_size, self.num_bands, self.resonance_dim)
                next_real = radius * ((resonant_real * cos_w) - (resonant_imag * sin_w)) + drive
                next_imag = radius * ((resonant_real * sin_w) + (resonant_imag * cos_w))
                resonant_real = next_real
                resonant_imag = next_imag

                amplitude = torch.sqrt(next_real.square() + next_imag.square() + 1.0e-6).mean(dim=-1)
                phase_gate = torch.sigmoid(
                    self.band_phase_scale.view(1, self.num_bands) * (drive * next_real).mean(dim=-1)
                    + self.band_phase_bias.view(1, self.num_bands)
                )
                gold = torch.exp(-((amplitude - gold_center) / gold_width).square())
                band_salience = phase_gate * gold
                router_logits = self.band_router(band_input) + (self.router_gain * band_salience) + self.router_bias
                band_weights = torch.softmax(router_logits, dim=-1)
                routed_resonance = (band_weights.unsqueeze(-1) * torch.tanh(next_real)).sum(dim=1)
                router_entropy = -(band_weights * band_weights.clamp_min(1.0e-6).log()).sum(dim=-1) / math.log(
                    self.num_bands
                )
                router_sparsities.append(1.0 - router_entropy)
            else:
                band_weights = x.new_full((batch_size, self.num_bands), 1.0 / float(self.num_bands))
                routed_resonance = x.new_zeros(batch_size, self.resonance_dim)
                router_sparsities.append(x.new_zeros(batch_size))

            gru_input = torch.cat([token_feat, self.res_to_hidden(routed_resonance), self.read_to_hidden(read_value)], dim=-1)
            hidden = self.gru(gru_input, hidden)

            if self.use_memory:
                read_query = torch.tanh(self.read_query(torch.cat([hidden, self.res_to_hidden(routed_resonance)], dim=-1)))
                phase_bias = (memory_signature * band_weights.unsqueeze(1)).sum(dim=-1)
                read_scores = (
                    (memory_keys * read_query.unsqueeze(1)).sum(dim=-1)
                    + (self.read_strength_gain * memory_strength)
                    + (self.phase_match_gain * phase_bias)
                )
                read_attn = torch.softmax(read_scores, dim=-1)
                read_value = (read_attn.unsqueeze(-1) * memory_values).sum(dim=1)
                read_strengths.append((read_attn * memory_strength).sum(dim=-1))

                fused_state = self.fuse(
                    torch.cat([hidden, self.res_to_hidden(routed_resonance), self.read_to_hidden(read_value)], dim=-1)
                )
                write_source = torch.cat([fused_state, self.res_to_hidden(routed_resonance)], dim=-1)
                write_query = torch.tanh(self.write_query(write_source))
                write_scores = (memory_keys * write_query.unsqueeze(1)).sum(dim=-1) + memory_strength
                write_attn = torch.softmax(write_scores, dim=-1)
                write_phase_match = (write_attn * phase_bias).sum(dim=-1)
                homeostatic_bias = self.homeostasis_gain * (self.target_write_rate - running_write_rate) if self.use_homeostasis else 0.0
                write_gate = torch.sigmoid(self.write_gate(write_source).squeeze(-1) + write_phase_match + homeostatic_bias)
                payload_key = torch.tanh(self.write_key(write_source))
                payload_value = torch.tanh(self.write_value(write_source))
                write_scale = (write_attn * write_gate.unsqueeze(-1)).unsqueeze(-1)
                memory_keys = (memory_decay * memory_keys) + (write_scale * payload_key.unsqueeze(1))
                memory_values = (memory_decay * memory_values) + (write_scale * payload_value.unsqueeze(1))
                memory_strength = (memory_decay * memory_strength) + (write_attn * write_gate.unsqueeze(-1))
                memory_signature = (memory_decay * memory_signature) + (write_scale * band_weights.unsqueeze(1))
                memory_signature = memory_signature / memory_signature.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
                running_write_rate = (0.95 * running_write_rate) + (0.05 * write_gate.detach())
                write_rates.append(write_gate)
                active_fracs.append((memory_strength > 0.10).float().mean(dim=-1))
            else:
                read_value = x.new_zeros(batch_size, self.hidden_dim)
                fused_state = self.fuse(
                    torch.cat([hidden, self.res_to_hidden(routed_resonance), self.read_to_hidden(read_value)], dim=-1)
                )
                read_strengths.append(x.new_zeros(batch_size))
                write_rates.append(x.new_zeros(batch_size))
                active_fracs.append(x.new_zeros(batch_size))

            hidden_steps.append(fused_state)
            logits_steps.append(self.readout(fused_state))

        logits = torch.stack(logits_steps, dim=1)
        sequence_features = torch.stack(hidden_steps, dim=1)
        write_rate = torch.stack(write_rates, dim=1).mean()
        active_fraction = torch.stack(active_fracs, dim=1).mean()
        read_strength = torch.stack(read_strengths, dim=1).mean()
        router_sparsity = torch.stack(router_sparsities, dim=1).mean()
        return {
            "logits": logits,
            "sequence_features": sequence_features,
            "event_rate": write_rate,
            "active_fraction": active_fraction,
            "router_sparsity": router_sparsity,
            "read_strength": read_strength,
        }
