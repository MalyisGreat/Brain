from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _build_lobe_masks(input_size: int, num_lobes: int) -> Tensor:
    if num_lobes < 2:
        raise ValueError("PolarisSequenceModel requires at least two lobes.")
    masks = torch.zeros(num_lobes, input_size, dtype=torch.float32)
    split = max(1, input_size // 2)
    masks[0, :split] = 1.0
    masks[1, split:] = 1.0
    for idx in range(2, num_lobes):
        masks[idx] = 1.0
    return masks


@dataclass
class CRPNState:
    real: Tensor
    imag: Tensor
    carrier: Tensor


@dataclass
class CRPNStepCache:
    apical_drive: Tensor
    predictive: Tensor
    predictive_gate_bias: Tensor
    carrier_context: Tensor
    cos_w: Tensor
    sin_w: Tensor
    damping: Tensor


class CRPNLobe(nn.Module):
    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int,
        branches: int,
        mask: Tensor,
        base_period: float,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.branches = branches
        self.register_buffer("mask", mask.to(dtype=torch.float32))
        self.input_proj = nn.Linear(input_size, branches)
        self.hidden_proj = nn.Linear(hidden_size, branches)
        self.apical_proj = nn.Linear(context_size, branches)
        self.carrier_context_proj = nn.Linear(context_size, 2, bias=False)
        self.carrier_summary_proj = nn.Linear(hidden_size, 2)
        self.readout = nn.Linear(branches, hidden_size)
        self.predictive_proj = nn.Linear(context_size, hidden_size)
        branch_positions = torch.linspace(0.0, 1.0, branches)
        base_freq = (2.0 * math.pi) / base_period
        self.branch_freq = nn.Parameter(base_freq * (0.7 + 0.6 * branch_positions))
        self.damping = nn.Parameter(torch.full((branches,), 0.92))
        self.phase_gain = nn.Parameter(torch.full((branches,), 3.0))
        self.branch_gain = nn.Parameter(torch.ones(branches))
        self.phase_bias = nn.Parameter(torch.zeros(branches))
        self.output_signal_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output_predictive_proj = nn.Linear(hidden_size, hidden_size)

    def init_state(self, batch_size: int, device: torch.device) -> CRPNState:
        return CRPNState(
            real=torch.zeros(batch_size, self.branches, device=device),
            imag=torch.zeros(batch_size, self.branches, device=device),
            carrier=torch.zeros(batch_size, 2, device=device),
        )

    def build_step_cache(self, context: Tensor) -> CRPNStepCache:
        predictive = torch.tanh(self.predictive_proj(context))
        frequency = self.branch_freq.unsqueeze(0)
        return CRPNStepCache(
            apical_drive=self.apical_proj(context),
            predictive=predictive,
            predictive_gate_bias=self.output_predictive_proj(predictive),
            carrier_context=self.carrier_context_proj(context),
            cos_w=torch.cos(frequency),
            sin_w=torch.sin(frequency),
            damping=torch.sigmoid(self.damping).unsqueeze(0),
        )

    def forward_step(self, x_t: Tensor, context: Tensor, summary: Tensor, state: CRPNState, cache: CRPNStepCache | None = None) -> tuple[Tensor, dict[str, Tensor], CRPNState]:
        step_cache = cache if cache is not None else self.build_step_cache(context)
        masked_x = x_t * self.mask
        drive = self.input_proj(masked_x) + self.hidden_proj(summary) + step_cache.apical_drive

        real = step_cache.damping * ((state.real * step_cache.cos_w) - (state.imag * step_cache.sin_w)) + drive
        imag = step_cache.damping * ((state.real * step_cache.sin_w) + (state.imag * step_cache.cos_w))
        amplitude = torch.sqrt((real.square() + imag.square()).clamp_min(1e-6))

        carrier = torch.tanh(step_cache.carrier_context + self.carrier_summary_proj(summary)) + (0.35 * state.carrier)
        carrier = carrier / carrier.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        phase_align = ((real * carrier[:, :1]) + (imag * carrier[:, 1:2])) / amplitude
        phase_gate = torch.sigmoid((self.phase_gain.unsqueeze(0) * phase_align) + self.phase_bias.unsqueeze(0))
        branch_activity = torch.tanh(self.branch_gain.unsqueeze(0) * amplitude) * phase_gate

        lobe_signal = self.readout(branch_activity)
        predictive_gate = torch.sigmoid(self.output_signal_proj(lobe_signal) + step_cache.predictive_gate_bias)
        lobe_output = torch.tanh(lobe_signal + (predictive_gate * step_cache.predictive))

        metrics = {
            "event_rate": (phase_gate > 0.55).float().mean(dim=-1),
            "active_fraction": (branch_activity.abs() > 0.20).float().mean(dim=-1),
            "phase_alignment": phase_align.mean(dim=-1),
        }
        return lobe_output, metrics, CRPNState(real=real, imag=imag, carrier=carrier)


class PolarisSequenceModel(nn.Module):
    """
    POLARIS prototype with CRPN lobes.

    Stable integration contract:
    - constructor accepts `input_size` and `context_size`
    - forward signature is `model(x, context)`
    """

    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int = 48,
        num_lobes: int = 3,
        branches_per_lobe: int = 4,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.num_lobes = num_lobes
        masks = _build_lobe_masks(input_size, num_lobes)
        base_periods = torch.linspace(4.0, 18.0, num_lobes)
        self.lobes = nn.ModuleList(
            [
                CRPNLobe(
                    input_size=input_size,
                    context_size=context_size,
                    hidden_size=hidden_size,
                    branches=branches_per_lobe,
                    mask=masks[idx],
                    base_period=float(base_periods[idx].item()),
                )
                for idx in range(num_lobes)
            ]
        )
        self.router = nn.Sequential(
            nn.Linear(hidden_size + context_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, num_lobes),
        )
        self.router_gain = nn.Parameter(torch.tensor(1.15))
        self.salience_gain = nn.Parameter(torch.tensor(1.0))
        self.summary_proj = nn.Linear(hidden_size * 2, hidden_size)
        self.classifier = nn.Sequential(
            nn.LayerNorm((hidden_size * 3) + context_size),
            nn.Linear((hidden_size * 3) + context_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def route_lobes(self, stacked: Tensor, summary: Tensor, context: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        router_logits = self.router(torch.cat([summary, context], dim=-1))
        salience = stacked.norm(dim=-1)
        sharpen = torch.clamp(self.router_gain, min=0.5, max=2.5)
        router_weights = torch.softmax(router_logits + (self.salience_gain * sharpen * salience), dim=-1)
        routed = (router_weights.unsqueeze(-1) * stacked).sum(dim=1)
        router_entropy = -(router_weights * router_weights.clamp_min(1e-6).log()).sum(dim=-1) / math.log(self.num_lobes)
        return routed, router_weights, router_entropy

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected x shaped [batch, time, input_size].")
        if context.ndim != 2:
            raise ValueError("Expected context shaped [batch, context_size].")
        batch_size, seq_len, _ = x.shape
        device = x.device
        summary = torch.zeros(batch_size, self.hidden_size, device=device)
        lobe_states = [lobe.init_state(batch_size, device) for lobe in self.lobes]
        lobe_caches = [lobe.build_step_cache(context) for lobe in self.lobes]
        time_outputs: list[Tensor] = []
        event_rates: list[Tensor] = []
        active_fracs: list[Tensor] = []
        phase_alignments: list[Tensor] = []
        router_entropies: list[Tensor] = []

        for step in range(seq_len):
            x_t = x[:, step]
            lobe_outputs: list[Tensor] = []
            lobe_event_rates: list[Tensor] = []
            lobe_active: list[Tensor] = []
            lobe_phase: list[Tensor] = []
            new_states: list[CRPNState] = []
            for lobe, state, cache in zip(self.lobes, lobe_states, lobe_caches):
                out, metrics, next_state = lobe.forward_step(x_t, context, summary, state, cache=cache)
                lobe_outputs.append(out)
                lobe_event_rates.append(metrics["event_rate"])
                lobe_active.append(metrics["active_fraction"])
                lobe_phase.append(metrics["phase_alignment"])
                new_states.append(next_state)
            lobe_states = new_states
            stacked = torch.stack(lobe_outputs, dim=1)
            routed, router_weights, router_entropy = self.route_lobes(stacked, summary, context)
            summary = torch.tanh(self.summary_proj(torch.cat([summary, routed], dim=-1)))
            time_outputs.append(summary)
            event_rates.append(torch.stack(lobe_event_rates, dim=1).mean(dim=1))
            active_fracs.append(torch.stack(lobe_active, dim=1).mean(dim=1))
            phase_alignments.append(torch.stack(lobe_phase, dim=1).mean(dim=1))
            router_entropies.append(router_entropy)

        sequence = torch.stack(time_outputs, dim=1)
        pooled = torch.cat(
            [
                sequence.mean(dim=1),
                sequence.max(dim=1).values,
                sequence[:, -1],
                context,
            ],
            dim=-1,
        )
        logits = self.classifier(pooled).squeeze(-1)
        return {
            "logits": logits,
            "sequence_features": sequence,
            "event_rate": torch.stack(event_rates, dim=1).mean(),
            "active_fraction": torch.stack(active_fracs, dim=1).mean(),
            "phase_alignment": torch.stack(phase_alignments, dim=1).mean(),
            "router_sparsity": 1.0 - torch.stack(router_entropies, dim=1).mean(),
        }
