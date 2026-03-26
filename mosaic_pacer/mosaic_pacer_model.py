from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _build_lobe_masks(input_size: int, num_lobes: int) -> Tensor:
    if input_size < 1:
        raise ValueError("input_size must be positive.")
    if num_lobes < 1:
        raise ValueError("num_lobes must be positive.")

    masks = torch.zeros(num_lobes, input_size, dtype=torch.float32)
    if num_lobes == 1:
        masks[0].fill_(1.0)
        return masks

    chunk = max(1, math.ceil(input_size / max(1, num_lobes - 1)))
    for idx in range(num_lobes - 1):
        start = min(input_size, idx * chunk)
        end = min(input_size, start + chunk)
        masks[idx, start:end] = 1.0
    masks[-1].fill_(1.0)
    return masks


@dataclass
class ResonatorState:
    real: Tensor
    imag: Tensor


@dataclass
class ResonatorCoefficients:
    cos_w: Tensor
    sin_w: Tensor
    damping: Tensor
    drive_gain: Tensor


@dataclass
class PacerLobeState:
    proximal: ResonatorState
    lateral: ResonatorState
    apical: ResonatorState
    modulatory: ResonatorState
    summary: Tensor


@dataclass
class PacerLobeCache:
    proximal: ResonatorCoefficients
    lateral: ResonatorCoefficients
    apical: ResonatorCoefficients
    modulatory: ResonatorCoefficients
    apical_drive: Tensor


class ResonantCompartment(nn.Module):
    def __init__(self, width: int, base_period: float) -> None:
        super().__init__()
        position = torch.linspace(0.0, 1.0, width, dtype=torch.float32)
        base_frequency = (2.0 * math.pi) / max(base_period, 1.0)
        self.register_buffer("base_frequency", base_frequency * (0.75 + (0.5 * position)))
        self.frequency_scale = nn.Parameter(torch.zeros(width))
        self.damping_logit = nn.Parameter(torch.full((width,), 0.4))
        self.drive_gain = nn.Parameter(torch.ones(width))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> ResonatorState:
        zeros = torch.zeros(batch_size, self.base_frequency.shape[0], device=device, dtype=dtype)
        return ResonatorState(real=zeros, imag=zeros.clone())

    def coefficients(self) -> ResonatorCoefficients:
        scale = 0.7 + (0.6 * torch.sigmoid(self.frequency_scale))
        frequency = self.base_frequency * scale
        return ResonatorCoefficients(
            cos_w=torch.cos(frequency).unsqueeze(0),
            sin_w=torch.sin(frequency).unsqueeze(0),
            damping=(0.55 + (0.4 * torch.sigmoid(self.damping_logit))).unsqueeze(0),
            drive_gain=self.drive_gain.unsqueeze(0),
        )

    def forward(self, drive: Tensor, state: ResonatorState, coeffs: ResonatorCoefficients | None = None) -> tuple[Tensor, Tensor, ResonatorState]:
        cached = coeffs if coeffs is not None else self.coefficients()
        shaped_drive = torch.tanh(drive) * cached.drive_gain

        real = (cached.damping * ((state.real * cached.cos_w) - (state.imag * cached.sin_w))) + shaped_drive
        imag = cached.damping * ((state.real * cached.sin_w) + (state.imag * cached.cos_w))
        amplitude = torch.sqrt(real.square() + imag.square() + 1.0e-6)
        phase = torch.stack([real, imag], dim=-1) / amplitude.unsqueeze(-1)
        return amplitude, phase, ResonatorState(real=real, imag=imag)


class PacerLobe(nn.Module):
    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int,
        workspace_size: int,
        cells_per_lobe: int,
        mask: Tensor,
        base_period: float,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.cells_per_lobe = cells_per_lobe
        self.register_buffer("mask", mask.to(dtype=torch.float32))

        self.proximal_proj = nn.Linear(input_size, cells_per_lobe)
        self.lateral_proj = nn.Linear(hidden_size, cells_per_lobe)
        self.apical_proj = nn.Linear(context_size, cells_per_lobe)
        self.modulatory_proj = nn.Linear(workspace_size, cells_per_lobe)

        self.proximal_resonator = ResonantCompartment(cells_per_lobe, max(4.0, base_period))
        self.lateral_resonator = ResonantCompartment(cells_per_lobe, max(6.0, base_period + 2.0))
        self.apical_resonator = ResonantCompartment(cells_per_lobe, max(9.0, base_period + 5.0))
        self.modulatory_resonator = ResonantCompartment(cells_per_lobe, max(12.0, base_period + 8.0))

        self.coherence_gain = nn.Parameter(torch.full((cells_per_lobe,), 2.4))
        self.coherence_bias = nn.Parameter(torch.full((cells_per_lobe,), -0.25))
        self.coherence_reliability_gain = nn.Parameter(torch.full((cells_per_lobe,), 0.65))
        self.drive_gate_gain = nn.Parameter(torch.full((cells_per_lobe,), 0.55))
        self.compartment_mixer = nn.Sequential(
            nn.LayerNorm(cells_per_lobe * 4),
            nn.Linear(cells_per_lobe * 4, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.activity_readout = nn.Linear(cells_per_lobe, hidden_size)
        self.summary_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)
        pair_indices = torch.triu_indices(4, 4, 1)
        self.register_buffer("pair_left", pair_indices[0], persistent=False)
        self.register_buffer("pair_right", pair_indices[1], persistent=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> PacerLobeState:
        return PacerLobeState(
            proximal=self.proximal_resonator.init_state(batch_size, device, dtype),
            lateral=self.lateral_resonator.init_state(batch_size, device, dtype),
            apical=self.apical_resonator.init_state(batch_size, device, dtype),
            modulatory=self.modulatory_resonator.init_state(batch_size, device, dtype),
            summary=torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype),
        )

    def build_step_cache(self, context: Tensor) -> PacerLobeCache:
        return PacerLobeCache(
            proximal=self.proximal_resonator.coefficients(),
            lateral=self.lateral_resonator.coefficients(),
            apical=self.apical_resonator.coefficients(),
            modulatory=self.modulatory_resonator.coefficients(),
            apical_drive=self.apical_proj(context),
        )

    def summarize_coherence(self, amplitudes: Tensor, phases: Tensor) -> tuple[Tensor, Tensor]:
        pair_alignment = (phases[:, self.pair_left] * phases[:, self.pair_right]).sum(dim=-1)
        pair_strength = torch.sqrt((amplitudes[:, self.pair_left] * amplitudes[:, self.pair_right]).clamp_min(1.0e-6))
        weighted_alignment = (pair_alignment * pair_strength).sum(dim=1) / pair_strength.sum(dim=1).clamp_min(1.0e-6)
        reliability = pair_strength.mean(dim=1)
        reliability = reliability / (1.0 + reliability)
        return weighted_alignment.clamp(-1.0, 1.0), reliability.clamp(0.0, 1.0)

    def forward_step(
        self,
        x_t: Tensor,
        context: Tensor,
        workspace: Tensor,
        state: PacerLobeState,
        cache: PacerLobeCache | None = None,
    ) -> tuple[Tensor, dict[str, Tensor], PacerLobeState]:
        step_cache = cache if cache is not None else self.build_step_cache(context)
        masked_x = x_t * self.mask
        proximal_drive = self.proximal_proj(masked_x)
        lateral_drive = self.lateral_proj(state.summary)
        modulatory_drive = self.modulatory_proj(workspace)

        proximal_amp, proximal_phase, proximal_state = self.proximal_resonator(proximal_drive, state.proximal, coeffs=step_cache.proximal)
        lateral_amp, lateral_phase, lateral_state = self.lateral_resonator(lateral_drive, state.lateral, coeffs=step_cache.lateral)
        apical_amp, apical_phase, apical_state = self.apical_resonator(step_cache.apical_drive, state.apical, coeffs=step_cache.apical)
        modulatory_amp, modulatory_phase, modulatory_state = self.modulatory_resonator(modulatory_drive, state.modulatory, coeffs=step_cache.modulatory)

        amplitudes = torch.stack([proximal_amp, lateral_amp, apical_amp, modulatory_amp], dim=1)
        phases = torch.stack([proximal_phase, lateral_phase, apical_phase, modulatory_phase], dim=1)
        coherence, reliability = self.summarize_coherence(amplitudes, phases)
        coherence_norm = (coherence + 1.0) * 0.5
        activity_envelope = torch.tanh(amplitudes.mean(dim=1))
        modulatory_tone = torch.tanh(modulatory_amp)
        drive_prior = torch.tanh(proximal_amp)
        coherence_gate = torch.sigmoid(
            (self.coherence_gain.unsqueeze(0) * coherence)
            + self.coherence_bias.unsqueeze(0)
            + (0.35 * modulatory_tone)
            + (self.coherence_reliability_gain.unsqueeze(0) * reliability)
            + (self.drive_gate_gain.unsqueeze(0) * drive_prior)
        )
        gated_activity = activity_envelope * coherence_gate

        mixed = torch.cat([proximal_amp, lateral_amp, apical_amp, modulatory_amp], dim=-1)
        candidate = torch.tanh(self.compartment_mixer(mixed) + self.activity_readout(gated_activity))
        update_gate = torch.sigmoid(self.summary_gate(torch.cat([candidate, state.summary], dim=-1)))
        summary = self.output_norm(((1.0 - update_gate) * state.summary) + (update_gate * candidate))

        metrics = {
            "event_rate": (coherence_gate > 0.55).float().mean(dim=-1),
            "active_fraction": (candidate.abs() > 0.15).float().mean(dim=-1),
            "coherence": coherence_norm.mean(dim=-1),
            "coherence_gate": coherence_gate.mean(dim=-1),
            "coherence_reliability": reliability.mean(dim=-1),
        }
        next_state = PacerLobeState(
            proximal=proximal_state,
            lateral=lateral_state,
            apical=apical_state,
            modulatory=modulatory_state,
            summary=summary,
        )
        return summary, metrics, next_state


class MosaicPacerSequenceModel(nn.Module):
    """
    MOSAIC prototype with PACER neurons and an explicit workspace/router stack.

    Integration contract:
    - constructible with `input_size` and `context_size`
    - forward signature `model(x, context)`
    """

    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        hidden_size: int = 48,
        num_lobes: int = 3,
        cells_per_lobe: int = 12,
        workspace_slots: int = 2,
        branches: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_size < 8:
            raise ValueError("hidden_size must be at least 8.")
        if cells_per_lobe < 4 and branches is None:
            raise ValueError("cells_per_lobe must be at least 4.")
        if workspace_slots < 1:
            raise ValueError("workspace_slots must be positive.")

        effective_cells = branches if branches is not None else cells_per_lobe
        if effective_cells < 4:
            raise ValueError("effective PACER cell count must be at least 4.")

        self.input_size = input_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.num_lobes = num_lobes
        self.cells_per_lobe = effective_cells
        self.workspace_slots = workspace_slots

        masks = _build_lobe_masks(input_size, num_lobes)
        base_periods = torch.linspace(5.0, 17.0, steps=max(1, num_lobes), dtype=torch.float32)
        self.lobes = nn.ModuleList(
            [
                PacerLobe(
                    input_size=input_size,
                    context_size=context_size,
                    hidden_size=hidden_size,
                    workspace_size=hidden_size,
                    cells_per_lobe=effective_cells,
                    mask=masks[idx],
                    base_period=float(base_periods[idx].item()),
                )
                for idx in range(num_lobes)
            ]
        )
        router_width = (hidden_size * (workspace_slots + 1)) + context_size
        self.router = nn.Sequential(
            nn.LayerNorm(router_width),
            nn.Linear(router_width, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, workspace_slots * num_lobes),
        )
        self.router_gain = nn.Parameter(torch.tensor(1.35))
        slot_width = (hidden_size * 2) + context_size
        self.workspace_write_gate = nn.Linear(slot_width, hidden_size)
        self.workspace_candidate = nn.Sequential(
            nn.LayerNorm(slot_width),
            nn.Linear(slot_width, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.workspace_norm = nn.LayerNorm(hidden_size)
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
        )
        pooled_width = (hidden_size * 4) + context_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_width),
            nn.Linear(pooled_width, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def route_lobes(self, lobe_stack: Tensor, summary: Tensor, workspace: Tensor, context: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch_size = lobe_stack.shape[0]
        router_input = torch.cat([summary, workspace.reshape(batch_size, -1), context], dim=-1)
        router_logits = self.router(router_input).view(batch_size, self.workspace_slots, self.num_lobes)
        salience = lobe_stack.norm(dim=-1).unsqueeze(1)
        router_weights = torch.softmax(router_logits + (self.router_gain * salience), dim=-1)
        routed_slots = torch.einsum("bsl,blh->bsh", router_weights, lobe_stack)
        router_entropy = -(
            router_weights * router_weights.clamp_min(1.0e-6).log()
        ).sum(dim=-1) / math.log(max(2, self.num_lobes))
        return routed_slots, router_weights, router_entropy

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected x shaped [batch, time, input_size].")
        if context.ndim != 2:
            raise ValueError("Expected context shaped [batch, context_size].")
        if x.shape[0] != context.shape[0]:
            raise ValueError("Batch size mismatch between x and context.")
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected x feature size {self.input_size}, got {x.shape[-1]}.")
        if context.shape[-1] != self.context_size:
            raise ValueError(f"Expected context size {self.context_size}, got {context.shape[-1]}.")
        if x.shape[1] < 1:
            raise ValueError("Sequence length must be at least 1.")

        batch_size, seq_len, _ = x.shape
        device = x.device
        dtype = x.dtype
        summary = torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype)
        workspace = torch.zeros(batch_size, self.workspace_slots, self.hidden_size, device=device, dtype=dtype)
        lobe_states = [lobe.init_state(batch_size, device, dtype) for lobe in self.lobes]
        lobe_caches = [lobe.build_step_cache(context) for lobe in self.lobes]

        time_outputs: list[Tensor] = []
        time_router_sparsity: list[Tensor] = []
        time_event_rate: list[Tensor] = []
        time_active_fraction: list[Tensor] = []
        time_coherence: list[Tensor] = []
        time_coherence_gate: list[Tensor] = []
        time_coherence_reliability: list[Tensor] = []

        for step in range(seq_len):
            x_t = x[:, step]
            lobe_outputs: list[Tensor] = []
            event_rates: list[Tensor] = []
            active_fractions: list[Tensor] = []
            coherences: list[Tensor] = []
            coherence_gates: list[Tensor] = []
            coherence_reliabilities: list[Tensor] = []
            next_states: list[PacerLobeState] = []

            workspace_summary = workspace.mean(dim=1)
            for lobe, state, cache in zip(self.lobes, lobe_states, lobe_caches):
                lobe_output, metrics, next_state = lobe.forward_step(x_t, context, workspace_summary, state, cache=cache)
                lobe_outputs.append(lobe_output)
                event_rates.append(metrics["event_rate"])
                active_fractions.append(metrics["active_fraction"])
                coherences.append(metrics["coherence"])
                coherence_gates.append(metrics["coherence_gate"])
                coherence_reliabilities.append(metrics["coherence_reliability"])
                next_states.append(next_state)
            lobe_states = next_states

            lobe_stack = torch.stack(lobe_outputs, dim=1)
            routed_slots, router_weights, router_entropy = self.route_lobes(lobe_stack, summary, workspace, context)

            slot_context = context.unsqueeze(1).expand(-1, self.workspace_slots, -1)
            slot_inputs = torch.cat([workspace, routed_slots, slot_context], dim=-1)
            write_gate = torch.sigmoid(self.workspace_write_gate(slot_inputs))
            candidate_slots = torch.tanh(self.workspace_candidate(slot_inputs))
            workspace = self.workspace_norm(((1.0 - write_gate) * workspace) + (write_gate * candidate_slots))

            workspace_summary = workspace.mean(dim=1)
            summary = self.summary_proj(torch.cat([summary, workspace_summary], dim=-1))
            time_outputs.append(summary)

            time_router_sparsity.append(1.0 - router_entropy.mean(dim=-1))
            time_event_rate.append(torch.stack(event_rates, dim=1).mean(dim=1))
            time_active_fraction.append(torch.stack(active_fractions, dim=1).mean(dim=1))
            time_coherence.append(torch.stack(coherences, dim=1).mean(dim=1))
            time_coherence_gate.append(torch.stack(coherence_gates, dim=1).mean(dim=1))
            time_coherence_reliability.append(torch.stack(coherence_reliabilities, dim=1).mean(dim=1))

        sequence = torch.stack(time_outputs, dim=1)
        workspace_summary = workspace.mean(dim=1)
        pooled = torch.cat(
            [
                sequence.mean(dim=1),
                sequence.max(dim=1).values,
                sequence[:, -1],
                workspace_summary,
                context,
            ],
            dim=-1,
        )
        logits = self.classifier(pooled).squeeze(-1)
        return {
            "logits": logits,
            "sequence_features": sequence,
            "event_rate": torch.stack(time_event_rate, dim=1).mean().clamp(0.0, 1.0),
            "active_fraction": torch.stack(time_active_fraction, dim=1).mean().clamp(0.0, 1.0),
            "coherence": torch.stack(time_coherence, dim=1).mean().clamp(0.0, 1.0),
            "coherence_gate": torch.stack(time_coherence_gate, dim=1).mean().clamp(0.0, 1.0),
            "coherence_reliability": torch.stack(time_coherence_reliability, dim=1).mean().clamp(0.0, 1.0),
            "router_sparsity": torch.stack(time_router_sparsity, dim=1).mean().clamp(0.0, 1.0),
            "workspace_norm": workspace_summary.norm(dim=-1).mean(),
        }


__all__ = ["MosaicPacerSequenceModel"]
