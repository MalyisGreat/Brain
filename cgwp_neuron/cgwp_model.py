from __future__ import annotations

import random
from collections import deque
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_branch_mask(input_dim: int = 6) -> Tensor:
    if input_dim == 6:
        mask = torch.zeros(4, input_dim, dtype=torch.float32)
        mask[0, [0, 1]] = 1.0
        mask[1, [2, 3]] = 1.0
        mask[2, [1, 4]] = 1.0
        mask[3, [3, 5]] = 1.0
        return mask

    if input_dim == 4:
        mask = torch.zeros(6, input_dim, dtype=torch.float32)
        mask[0, [0, 3]] = 1.0
        mask[1, [0, 2]] = 1.0
        mask[2, [1, 3]] = 1.0
        mask[3, [1, 2]] = 1.0
        mask[4, [0, 2, 3]] = 1.0
        mask[5, [1, 2, 3]] = 1.0
        return mask

    raise ValueError(f"Unsupported input_dim={input_dim} for explicit CGWP branch masks.")


def generate_cgwp_data(
    n_samples: int,
    seq_len: int = 64,
    input_dim: int = 6,
    context_dim: int = 2,
    noise_std: float = 0.06,
    device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Label formation depends jointly on:
    - the active basal branch pattern
    - whether the context matches that branch family
    - whether the branch drive falls in the preferred mid-range window

    This prevents the task from being solvable from context alone.
    """
    xs = noise_std * torch.randn(n_samples, seq_len, input_dim, dtype=torch.float32)
    contexts = torch.zeros(n_samples, context_dim, dtype=torch.float32)
    ys = torch.zeros(n_samples, dtype=torch.float32)
    branch_mask = build_branch_mask(input_dim)

    for idx in range(n_samples):
        branch = random.randrange(branch_mask.shape[0])
        context_idx = branch % context_dim
        matching_context = random.random() < 0.5
        windowed_amplitude = random.random() < 0.5
        contexts[idx, context_idx if matching_context else 1 - context_idx] = 1.0
        amplitude = 0.55 if windowed_amplitude else 1.25
        ys[idx] = 1.0 if matching_context and windowed_amplitude else 0.0

        start = random.randint(4, seq_len - 8)
        active_inputs = torch.where(branch_mask[branch] > 0.0)[0].tolist()
        for offset in range(3):
            xs[idx, start + offset, active_inputs] += amplitude

        distractor_branch = (branch + random.randint(1, 3)) % branch_mask.shape[0]
        distractor_inputs = torch.where(branch_mask[distractor_branch] > 0.0)[0].tolist()
        distractor_start = random.randint(0, seq_len - 6)
        for offset in range(2):
            xs[idx, distractor_start + offset, distractor_inputs] += 0.35

    return xs.to(device), contexts.to(device), ys.to(device)


class CGWPNeuron(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        context_dim: int = 2,
        branch_mask: Tensor | None = None,
        delay_steps: Sequence[int] = (),
        phase_modulation: bool = False,
        branch_competition: bool = True,
        duty_cycle_calibration: bool = True,
    ) -> None:
        super().__init__()
        resolved_mask = branch_mask if branch_mask is not None else build_branch_mask(input_dim)
        if resolved_mask.ndim != 2 or resolved_mask.shape[1] != input_dim:
            raise ValueError("branch_mask must have shape [branches, input_dim].")
        self.branches = int(resolved_mask.shape[0])
        self.register_buffer("branch_mask", resolved_mask.to(dtype=torch.float32))
        self.delay_steps = tuple(int(step) for step in delay_steps)
        self.max_delay = max(self.delay_steps, default=0)
        self.phase_modulation = phase_modulation and input_dim >= 4
        self.branch_competition = branch_competition and self.branches > 1
        self.duty_cycle_calibration = duty_cycle_calibration
        self.gain_logits = nn.Parameter(torch.randn(self.branches, input_dim) * 0.35)
        self.lambda_u = nn.Parameter(torch.tensor(0.72))
        self.theta_lo = nn.Parameter(torch.full((self.branches,), 0.25))
        self.theta_hi = nn.Parameter(torch.full((self.branches,), 0.80))
        self.alpha = nn.Parameter(torch.full((self.branches,), 8.0))
        self.gamma = nn.Parameter(torch.full((self.branches,), 0.78))
        self.context_proj = nn.Linear(context_dim, self.branches)
        self.reset_proj = nn.Linear(context_dim, self.branches)
        self.reset_bias = nn.Parameter(torch.full((self.branches,), -1.6))
        self.branch_weight = nn.Parameter(torch.full((self.branches,), 0.9))
        self.theta_s = nn.Parameter(torch.tensor(0.35))
        self.soma_scale = nn.Parameter(torch.tensor(4.0))
        self.duty_cycle_scale = nn.Parameter(torch.tensor(7.0))
        self.duty_cycle_bias = nn.Parameter(torch.full((self.branches,), -1.2))
        self.duty_cycle_mix = nn.Parameter(torch.tensor(-1.1))
        signal_mask = torch.zeros_like(self.branch_mask)
        signal_mask[:, : min(2, input_dim)] = self.branch_mask[:, : min(2, input_dim)]
        phase_mask = torch.zeros_like(self.branch_mask)
        if input_dim > 2:
            phase_mask[:, 2:] = self.branch_mask[:, 2:]
        self.register_buffer("signal_mask", signal_mask)
        self.register_buffer("phase_mask", phase_mask)
        if self.phase_modulation:
            self.phase_scale = nn.Parameter(torch.tensor(2.5))
            self.phase_bias = nn.Parameter(torch.full((self.branches,), -0.4))
        else:
            self.register_parameter("phase_scale", None)
            self.register_parameter("phase_bias", None)
        if self.delay_steps:
            self.delay_logits = nn.Parameter(torch.zeros(self.branches, len(self.delay_steps)))
            self.coincidence_scale = nn.Parameter(torch.tensor(0.5))
            self.window_mix_logit = nn.Parameter(torch.tensor(-0.35))
        else:
            self.register_parameter("delay_logits", None)
            self.register_parameter("coincidence_scale", None)
            self.register_parameter("window_mix_logit", None)
        if self.branch_competition:
            self.competition_scale = nn.Parameter(torch.tensor(7.0))
            self.competition_bias = nn.Parameter(torch.tensor(-0.9))
        else:
            self.register_parameter("competition_scale", None)
            self.register_parameter("competition_bias", None)

    def _duty_gate(self, duty_cycle: Tensor) -> Tensor:
        if not self.duty_cycle_calibration:
            return torch.ones_like(duty_cycle)
        return torch.sigmoid(self.duty_cycle_scale * duty_cycle + self.duty_cycle_bias)

    def forward(self, x: Tensor, context: Tensor, return_sequence_features: bool = False) -> dict[str, Tensor]:
        batch, seq_len, _ = x.shape
        gain = torch.tanh(1.6 * self.gain_logits)
        weights = self.branch_mask * gain
        u = torch.zeros(batch, self.branches, device=x.device)
        plateau = torch.zeros_like(u)
        support_trace = torch.zeros_like(u)
        context_gate = torch.sigmoid(self.context_proj(context))
        reset_gate = torch.sigmoid(self.reset_proj(context) + self.reset_bias)
        latest_window = torch.zeros_like(u)
        latest_coincidence = torch.zeros_like(u)
        latest_competition = torch.ones_like(u)
        latest_effective_event = torch.zeros_like(u)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None
        event_history: deque[Tensor] = deque(maxlen=max(1, self.max_delay))
        delay_mix = None if self.delay_logits is None else torch.softmax(self.delay_logits, dim=-1)

        for step in range(seq_len):
            if self.phase_modulation:
                signal_drive = F.linear(x[:, step], weights * self.signal_mask)
                phase_drive = F.linear(x[:, step], weights * self.phase_mask)
                phase_alignment = torch.sigmoid(self.phase_scale * phase_drive + self.phase_bias)
                branch_drive = signal_drive * (0.5 + phase_alignment)
            else:
                branch_drive = F.linear(x[:, step], weights)
            u = self.lambda_u * u + branch_drive
            event_lo = torch.sigmoid(self.alpha * (u - self.theta_lo))
            event_hi = torch.sigmoid(self.alpha * (self.theta_hi - u))
            latest_window = event_lo * event_hi
            event_core = latest_window
            if delay_mix is not None:
                delayed_terms = []
                for idx, delay in enumerate(self.delay_steps):
                    if len(event_history) >= delay:
                        delayed_terms.append(event_history[-delay])
                    else:
                        delayed_terms.append(torch.zeros_like(latest_window))
                delayed_stack = torch.stack(delayed_terms, dim=-1)
                delayed_support = (delayed_stack * delay_mix.unsqueeze(0)).sum(dim=-1)
                latest_coincidence = latest_window * delayed_support
                window_mix = torch.sigmoid(self.window_mix_logit)
                coincidence_gain = 1.0 + torch.sigmoid(self.coincidence_scale)
                event_core = torch.clamp(window_mix * latest_window + coincidence_gain * latest_coincidence, max=1.0)
            if self.competition_scale is not None and self.competition_bias is not None:
                centered_event = event_core - event_core.mean(dim=-1, keepdim=True)
                latest_competition = torch.sigmoid(self.competition_scale * centered_event + self.competition_bias)
                event_core = event_core * latest_competition
            gated_event = event_core * context_gate
            latest_effective_event = gated_event
            plateau = torch.maximum(self.gamma * plateau, gated_event) * (1.0 - reset_gate * gated_event)
            support_trace = support_trace + gated_event
            if sequence_features is not None:
                duty_cycle = support_trace / float(step + 1)
                plateau_features = plateau * self._duty_gate(duty_cycle)
                sequence_features.append(torch.cat([latest_window, plateau_features], dim=-1))
            event_history.append(latest_window.detach())

        duty_cycle = support_trace / float(seq_len)
        branch_state = plateau * self._duty_gate(duty_cycle) + torch.sigmoid(self.duty_cycle_mix) * duty_cycle
        soma_drive = (self.branch_weight * branch_state).sum(dim=-1)
        logits = self.soma_scale * (soma_drive - self.theta_s)
        active_fraction = (branch_state > 0.05).float().mean()
        output = {
            "logits": logits,
            "event_rate": latest_effective_event.mean(),
            "coincidence_rate": latest_coincidence.mean(),
            "active_fraction": active_fraction,
            "mask_sparsity": (self.branch_mask == 0.0).float().mean(),
            "effective_weight_sparsity": (weights.abs() < 0.05).float().mean(),
            "coherence": latest_competition.mean(),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        return output
