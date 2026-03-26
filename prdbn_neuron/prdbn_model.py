from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import Any, Optional, Tuple, Union

import torch
from torch import Tensor, nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _inverse_sigmoid_range(value: float, low: float, high: float) -> Tensor:
    scaled = (value - low) / max(high - low, 1.0e-6)
    scaled = min(max(scaled, 1.0e-4), 1.0 - 1.0e-4)
    return torch.tensor(math.log(scaled / (1.0 - scaled)), dtype=torch.float32)


def generate_prdbn_sequences(
    n_samples: int,
    seq_len: int = 64,
    preferred_interval: int = 4,
    wrong_intervals: tuple[int, int, int] = (2, 7, 9),
    slow_period: int = 32,
    good_amplitude: float = 0.65,
    noise_std: float = 0.03,
    device: str = "cpu",
    return_context: bool = False,
) -> Union[tuple[Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """
    Simple version of the locked shared benchmark.

    Inputs:
    - channels 0/1: two pulse families
    - channels 2/3: slow sin/cos phase

    Labels aim to mimic the locked task while keeping the data toy-sized. The
    context vector encodes the target family and whether the pulses should land
    in the positive (preferred) or negative phase window.
    """
    x = torch.zeros(n_samples, seq_len, 4, dtype=torch.float32)
    context = torch.zeros(n_samples, 3, dtype=torch.float32)
    y = torch.zeros(n_samples, dtype=torch.float32)
    t_axis = torch.arange(seq_len, dtype=torch.float32)
    phase_threshold = math.cos(0.42)

    for idx in range(n_samples):
        target_family = random.randrange(2)
        phase_slot = random.choice([0, 1])
        label = float(random.choice([0, 1]))
        context[idx, target_family] = 1.0
        context[idx, 2] = float(phase_slot)
        y[idx] = label

        phase_offset = random.random() * 2.0 * math.pi
        slow_phase = 2.0 * math.pi * t_axis / float(slow_period) + phase_offset
        x[idx, :, 2] = torch.sin(slow_phase)
        x[idx, :, 3] = torch.cos(slow_phase)

        preferred_mask = x[idx, :, 3] > phase_threshold
        opposite_mask = x[idx, :, 3] < -phase_threshold
        phase_mask = preferred_mask if phase_slot == 0 else opposite_mask
        bad_mask = opposite_mask if phase_slot == 0 else preferred_mask

        if label > 0.5:
            interval = preferred_interval
            amplitude = good_amplitude
            mask = phase_mask
        else:
            violated = random.choice(["interval", "phase", "amplitude"])
            interval = preferred_interval if violated != "interval" else random.choice(wrong_intervals)
            amplitude = good_amplitude if violated != "amplitude" else random.choice([0.2, 1.1])
            mask = bad_mask if violated == "phase" else phase_mask

        starts = [
            t
            for t in range(seq_len - interval)
            if bool(mask[t]) and bool(mask[t + interval])
        ]
        if not starts:
            max_start = max(0, seq_len - interval - 1)
            start = random.randint(0, max_start)
        else:
            start = random.choice(starts)
        x[idx, start, target_family] += amplitude
        x[idx, min(seq_len - 1, start + interval), target_family] += amplitude

        distractor_family = 1 - target_family
        distractor_interval = random.choice(wrong_intervals)
        distractor_amplitude = random.choice([good_amplitude, 0.32, 1.0])
        distractor_mask = preferred_mask if random.random() < 0.5 else opposite_mask
        distractor_starts = [
            t
            for t in range(seq_len - distractor_interval)
            if bool(distractor_mask[t]) and bool(distractor_mask[t + distractor_interval])
        ]
        if distractor_starts:
            d_start = random.choice(distractor_starts)
            x[idx, d_start, distractor_family] += distractor_amplitude
            x[idx, min(seq_len - 1, d_start + distractor_interval), distractor_family] += distractor_amplitude

        if random.random() < 0.5:
            noise_step = random.randrange(seq_len - 1)
            noise_channel = random.randrange(2)
            x[idx, noise_step, noise_channel] += random.uniform(0.15, 0.4)

        x[idx] += noise_std * torch.randn(seq_len, 4)

    x = x.to(device)
    context = context.to(device)
    y = y.to(device)
    if return_context:
        return x, context, y
    return x, y


@dataclass
class RunSummary:
    model: str
    dataset: str
    seed: int
    params: int
    best_epoch: int
    val_accuracy: float
    test_accuracy: float
    event_rate: float
    active_fraction: float
    benchmark_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PRDBNCell(nn.Module):
    """
    Phase-Resonant Dendritic Burst Neuron

    Mechanisms kept explicit in the forward pass:
    - multiple basal resonant branches
    - simple learned branch delays
    - separate apical pathway
    - phase-coherence term across branches
    - burst gate distinct from tonic state
    """

    def __init__(
        self,
        branches: int = 4,
        max_delay: int = 6,
        context_dim: int = 0,
        target_burst_rate: float = 0.20,
        fatigue_gain: float = 2.40,
        homeostasis_gain: float = 2.20,
    ) -> None:
        super().__init__()
        self.branches = branches
        self.max_delay = max_delay

        self.ff_weights = nn.Parameter(torch.randn(branches, 2, 2) * 0.18)
        apical_input = 2 + context_dim if context_dim else 2
        self.apical_proj = nn.Linear(apical_input, 1)
        self.tonic_proj = nn.Linear(branches * 2 + 1, 1)
        self.context_dim = context_dim

        init_periods = torch.tensor([3.0, 5.0, 7.0, 11.0], dtype=torch.float32)
        init_omega = (2.0 * math.pi / init_periods).clamp(0.05, math.pi - 0.05)
        self.raw_omega = nn.Parameter(torch.atanh((init_omega / math.pi) * 1.8 - 0.9))
        self.logit_rho = nn.Parameter(torch.zeros(branches))
        self.raw_delay = nn.Parameter(torch.linspace(0.1, 0.9, branches))
        self.phase_offsets = nn.Parameter(torch.linspace(0.0, math.pi, branches))
        self.alpha = nn.Parameter(torch.ones(branches))
        self.target_burst_rate = target_burst_rate
        self.fatigue_gain = fatigue_gain
        self.homeostasis_gain = homeostasis_gain

        self.raw_lambda_v = nn.Parameter(_inverse_sigmoid_range(0.72, 0.35, 0.95))
        self.raw_beta_a = nn.Parameter(_inverse_sigmoid_range(0.74, 0.35, 0.95))
        self.raw_eta = nn.Parameter(_inverse_sigmoid_range(0.24, 0.05, 0.60))
        self.raw_gamma_v = nn.Parameter(_inverse_sigmoid_range(2.8, 1.0, 8.0))
        self.raw_gamma_c = nn.Parameter(_inverse_sigmoid_range(2.4, 0.5, 6.0))
        self.raw_theta_v = nn.Parameter(_inverse_sigmoid_range(0.70, 0.05, 1.20))
        self.raw_theta_c = nn.Parameter(_inverse_sigmoid_range(0.76, 0.10, 0.95))
        self.raw_tonic_recur = nn.Parameter(_inverse_sigmoid_range(0.45, 0.0, 0.85))
        self.raw_tonic_inhibit = nn.Parameter(_inverse_sigmoid_range(0.22, 0.0, 0.60))

    def forward(
        self,
        x: Tensor,
        context: Optional[Tensor] = None,
        return_sequence_features: bool = False,
    ) -> dict[str, Tensor]:
        basal = x[..., :2]
        apical = x[..., 2:4]
        batch, seq_len, _ = x.shape

        z = x.new_zeros(batch, self.branches, 2)
        apical_state = x.new_zeros(batch)
        soma = x.new_zeros(batch)
        tonic = x.new_zeros(batch)
        last_burst = x.new_zeros(batch)
        burst_rate = x.new_full((batch,), self.target_burst_rate)
        burst_fatigue = x.new_zeros(batch)

        burst_sum = x.new_zeros(batch)
        coherence_sum = x.new_zeros(batch)
        magnitude_sum = x.new_zeros(batch)
        active_sum = x.new_zeros(batch)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None

        omega = math.pi * torch.sigmoid(self.raw_omega)
        rho = 0.78 + 0.19 * torch.sigmoid(self.logit_rho)
        delay_steps = torch.round(torch.sigmoid(self.raw_delay) * self.max_delay).long()
        alpha = 0.20 + 1.20 * torch.sigmoid(self.alpha)
        lambda_v = 0.35 + 0.60 * torch.sigmoid(self.raw_lambda_v)
        beta_a = 0.35 + 0.60 * torch.sigmoid(self.raw_beta_a)
        eta = 0.05 + 0.55 * torch.sigmoid(self.raw_eta)
        gamma_v = 1.0 + 7.0 * torch.sigmoid(self.raw_gamma_v)
        gamma_c = 0.5 + 5.5 * torch.sigmoid(self.raw_gamma_c)
        theta_v = 0.05 + 1.15 * torch.sigmoid(self.raw_theta_v)
        theta_c = 0.10 + 0.85 * torch.sigmoid(self.raw_theta_c)
        tonic_recur = 0.85 * torch.sigmoid(self.raw_tonic_recur)
        tonic_inhibit = 0.60 * torch.sigmoid(self.raw_tonic_inhibit)

        if self.context_dim > 0:
            if context is None:
                context = x.new_zeros(batch, self.context_dim)
            elif context.shape[-1] != self.context_dim:
                raise ValueError("Unexpected context dimensionality.")
        else:
            context = None

        for step in range(seq_len):
            delayed = torch.stack(
                [basal[:, max(0, step - int(delay_steps[k].item())), :] for k in range(self.branches)],
                dim=1,
            )
            drive = torch.einsum("bki,kij->bkj", delayed, self.ff_weights)

            cos = torch.cos(omega).view(1, self.branches)
            sin = torch.sin(omega).view(1, self.branches)
            zr = z[..., 0]
            zi = z[..., 1]
            rotated = torch.stack([cos * zr - sin * zi, sin * zr + cos * zi], dim=-1)
            z = rho.view(1, self.branches, 1) * rotated + drive

            magnitude = torch.sqrt((z**2).sum(dim=-1) + 1e-6)
            centered_magnitude = torch.relu(magnitude - (magnitude.mean(dim=-1, keepdim=True) + 0.08))
            phase = torch.atan2(z[..., 1], z[..., 0]) - self.phase_offsets.view(1, self.branches)
            coherence_x = torch.cos(phase).mean(dim=-1)
            coherence_y = torch.sin(phase).mean(dim=-1)
            coherence = torch.sqrt(coherence_x.square() + coherence_y.square() + 1e-6)

            apical_step = apical[:, step]
            if context is not None:
                apical_step = torch.cat([apical_step, context], dim=-1)
            apical_state = beta_a * apical_state + self.apical_proj(apical_step).squeeze(-1)
            apical_gate = torch.sigmoid(apical_state)
            basal_drive = (alpha.view(1, self.branches) * centered_magnitude).mean(dim=-1)
            soma = (
                lambda_v * soma
                + basal_drive * (0.20 + 0.80 * apical_gate)
                + eta * torch.tanh(apical_state)
                - tonic_inhibit * tonic.abs()
                - 0.35 * last_burst
            )
            homeostatic_bias = self.homeostasis_gain * (self.target_burst_rate - burst_rate)
            fatigue_penalty = self.fatigue_gain * burst_fatigue
            burst = torch.sigmoid(
                gamma_v * (soma - theta_v)
                + gamma_c * (coherence - theta_c)
                + homeostatic_bias
                - fatigue_penalty
            )

            tonic_features = torch.cat([z.reshape(batch, -1), apical_state.unsqueeze(-1)], dim=-1)
            tonic_candidate = torch.tanh(self.tonic_proj(tonic_features).squeeze(-1) + tonic_recur * tonic)
            tonic = (1.0 - burst) * tonic + burst * tonic_candidate

            burst_sum = burst_sum + burst
            coherence_sum = coherence_sum + coherence
            magnitude_sum = magnitude_sum + centered_magnitude.mean(dim=-1)
            active_sum = active_sum + (burst > 0.5).float()
            last_burst = burst
            burst_rate = 0.90 * burst_rate + 0.10 * burst.detach()
            burst_fatigue = 0.90 * burst_fatigue + 0.10 * burst.detach()
            if sequence_features is not None:
                step_feature = torch.cat(
                    [
                        z.reshape(batch, -1),
                        centered_magnitude,
                        coherence.unsqueeze(-1),
                        burst.unsqueeze(-1),
                        tonic.unsqueeze(-1),
                        apical_state.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                sequence_features.append(step_feature)

        features = torch.stack(
            [
                tonic,
                last_burst,
                burst_sum / seq_len,
                coherence_sum / seq_len,
                magnitude_sum / seq_len,
                apical_state,
            ],
            dim=-1,
        )
        output = {
            "features": features,
            "tonic": tonic,
            "burst": last_burst,
            "event_rate": (burst_sum / seq_len).mean(),
            "active_fraction": (active_sum / seq_len).mean(),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        return output


class PRDBNClassifier(nn.Module):
    def __init__(self, branches: int = 4, hidden: int = 16, context_dim: int = 3, **cell_kwargs: Any) -> None:
        super().__init__()
        self.cell = PRDBNCell(branches=branches, context_dim=context_dim, **cell_kwargs)
        self.head = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        x: Tensor,
        context: Optional[Tensor] = None,
        return_sequence_features: bool = False,
    ) -> dict[str, Tensor]:
        cell_out = self.cell(x, context=context, return_sequence_features=return_sequence_features)
        logits = self.head(cell_out["features"]).squeeze(-1)
        output = {
            "logits": logits,
            "tonic": cell_out["tonic"],
            "burst": cell_out["burst"],
            "event_rate": cell_out["event_rate"],
            "active_fraction": cell_out["active_fraction"],
        }
        if "sequence_features" in cell_out:
            output["sequence_features"] = cell_out["sequence_features"]
        return output
