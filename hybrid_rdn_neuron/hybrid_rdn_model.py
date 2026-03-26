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


def generate_multi_sine_data(
    n_samples: int,
    seq_len: int = 64,
    noise_std: float = 0.05,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    xs = torch.zeros(n_samples, seq_len, 1, dtype=torch.float32)
    ys = torch.zeros(n_samples, seq_len, 1, dtype=torch.float32)
    t = torch.arange(seq_len + 1, dtype=torch.float32)

    for idx in range(n_samples):
        signal = torch.zeros(seq_len + 1, dtype=torch.float32)
        n_comp = random.randint(2, 3)
        for _ in range(n_comp):
            period = random.uniform(4.0, 24.0)
            freq = 2.0 * math.pi / period
            phase = random.uniform(0.0, 2.0 * math.pi)
            amp = random.uniform(0.4, 1.0) / math.sqrt(n_comp)
            mod_period = random.uniform(36.0, 80.0)
            mod_phase = random.uniform(0.0, 2.0 * math.pi)
            mod = 1.0 + 0.2 * torch.sin((2.0 * math.pi / mod_period) * t + mod_phase)
            signal = signal + amp * mod * torch.sin(freq * t + phase)

        if random.random() < 0.5:
            center = random.uniform(8.0, seq_len - 8.0)
            width = random.uniform(2.0, 5.0)
            height = random.uniform(-0.8, 0.8)
            signal = signal + height * torch.exp(-0.5 * ((t - center) / width) ** 2)

        signal = signal + noise_std * torch.randn(seq_len + 1)
        signal = signal / (signal.std() + 1e-6)
        xs[idx, :, 0] = signal[:-1]
        ys[idx, :, 0] = signal[1:]

    return xs.to(device), ys.to(device)


def generate_phase_language_data(
    n_samples: int,
    seq_len: int = 72,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    vocab_size = 14
    xs = torch.zeros(n_samples, seq_len, dtype=torch.long)
    ys = torch.zeros(n_samples, seq_len, dtype=torch.long)

    for idx in range(n_samples):
        theme = random.randrange(3)
        slow_period = random.choice([9, 11, 13])
        fast_period = random.choice([3, 4, 5])
        slow_offset = random.randrange(slow_period)
        fast_offset = random.randrange(fast_period)
        tokens: list[int] = []

        for step in range(seq_len + 1):
            slow = math.sin(2.0 * math.pi * (step + slow_offset) / slow_period)
            fast = math.sin(2.0 * math.pi * (step + fast_offset) / fast_period)
            quadrant = 2 * int(slow >= 0.0) + int(fast >= 0.0)
            token = theme * 4 + quadrant
            if abs(slow) < 0.20 and abs(fast) < 0.35:
                token = 12
            elif abs(slow) < 0.20:
                token = 13
            if random.random() < 0.03:
                token = random.randrange(vocab_size)
            tokens.append(token)

        xs[idx] = torch.tensor(tokens[:-1], dtype=torch.long)
        ys[idx] = torch.tensor(tokens[1:], dtype=torch.long)

    return xs.to(device), ys.to(device)


class HybridRDNCell(nn.Module):
    """
    Hybrid Resonant Dendritic Neuron

    Each branch keeps:
    - an analog resonant path for smooth temporal transport
    - a selective coincidence path gated by phase alignment
    - a Goldilocks energy bump for mid-range branch activity
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        branches: int = 3,
        phase_gate: bool = True,
        goldilocks: bool = True,
        apical_size: int = 0,
        apical_selective_gate: bool = False,
        branch_periods: list[float] | None = None,
        branch_router: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.branches = branches
        self.phase_gate = phase_gate
        self.goldilocks = goldilocks
        self.apical_size = apical_size
        self.apical_selective_gate = apical_selective_gate
        self.branch_router = branch_router and branches > 1

        input_scale = 1.0 / math.sqrt(max(1, input_size))
        hidden_scale = 1.0 / math.sqrt(max(1, hidden_size))
        self.x_weight = nn.Parameter(torch.randn(branches, hidden_size, input_size) * input_scale)
        self.x_bias = nn.Parameter(torch.zeros(branches, hidden_size))
        self.h_weight = nn.Parameter(torch.randn(branches, hidden_size, hidden_size) * hidden_scale)
        self.soma_weight = nn.Parameter(torch.randn(branches, hidden_size, hidden_size) * hidden_scale)
        self.residual = nn.Linear(hidden_size, hidden_size, bias=False)
        if apical_size <= 0:
            self.register_parameter("apical_weight", None)
            self.register_parameter("apical_gate_weight", None)
            self.register_parameter("apical_gate_input_bias", None)
        else:
            apical_scale = 1.0 / math.sqrt(max(1, apical_size))
            self.apical_weight = nn.Parameter(torch.randn(branches, hidden_size, apical_size) * apical_scale)
            self.apical_gate_weight = nn.Parameter(torch.randn(branches, hidden_size, apical_size) * apical_scale)
            self.apical_gate_input_bias = nn.Parameter(torch.zeros(branches, hidden_size))

        if branch_periods is None:
            init_periods = torch.logspace(math.log10(3.0), math.log10(24.0), branches)
        else:
            period_tensor = torch.tensor(branch_periods, dtype=torch.float32)
            if int(period_tensor.numel()) != branches:
                raise ValueError(f"Expected {branches} branch periods, got {int(period_tensor.numel())}")
            init_periods = period_tensor
        init_omega = (2.0 * math.pi / init_periods).clamp(0.05, math.pi - 0.05)
        self.omega_raw = nn.Parameter(torch.atanh((init_omega / math.pi) * 1.8 - 0.9))
        self.r_raw = nn.Parameter(torch.full((branches,), 2.0))
        self.phase_scale = nn.Parameter(torch.ones(branches))
        self.phase_bias = nn.Parameter(torch.zeros(branches))
        self.apical_gate_scale = nn.Parameter(torch.ones(branches))
        self.apical_gate_bias = nn.Parameter(torch.zeros(branches))
        self.bump_center_raw = nn.Parameter(torch.zeros(branches))
        self.bump_width_raw = nn.Parameter(torch.zeros(branches))
        self.coincidence_mix_raw = nn.Parameter(torch.zeros(branches))
        self.adapt_decay_raw = nn.Parameter(torch.tensor(1.0))
        self.adapt_scale_raw = nn.Parameter(torch.tensor(-3.0))
        if self.branch_router:
            self.router_scale = nn.Parameter(torch.tensor(9.0))
            self.router_bias = nn.Parameter(torch.tensor(-2.5))
            self.router_floor_raw = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_parameter("router_scale", None)
            self.register_parameter("router_bias", None)
            self.register_parameter("router_floor_raw", None)
        self.norm = nn.LayerNorm(hidden_size)

    def init_state(self, batch_size: int, device: torch.device | str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.branches, self.hidden_size, device=device),
            torch.zeros(batch_size, self.branches, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
        )

    def forward(
        self,
        x_t: Tensor,
        state: tuple[Tensor, Tensor, Tensor, Tensor],
        apical_t: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor], dict[str, Tensor]]:
        h_prev, p_prev, q_prev, adapt_prev = state
        omega = math.pi * torch.sigmoid(self.omega_raw)
        radius = 0.80 + 0.19 * torch.sigmoid(self.r_raw)
        drive = torch.einsum("bi,koi->bko", x_t, self.x_weight) + self.x_bias.unsqueeze(0)
        drive = drive + torch.einsum("bj,koi->bko", h_prev, self.h_weight)
        apical_gate_input = None
        if self.apical_weight is not None and apical_t is not None:
            drive = drive + torch.einsum("bi,koi->bko", apical_t, self.apical_weight)
            if self.apical_gate_weight is not None and self.apical_gate_input_bias is not None:
                apical_gate_input = (
                    torch.einsum("bi,koi->bko", apical_t, self.apical_gate_weight)
                    + self.apical_gate_input_bias.unsqueeze(0)
                )

        cos_w = torch.cos(omega).view(1, self.branches, 1)
        sin_w = torch.sin(omega).view(1, self.branches, 1)
        radius_view = radius.view(1, self.branches, 1)
        p_state = radius_view * (cos_w * p_prev - sin_w * q_prev) + drive
        q_state = radius_view * (sin_w * p_prev + cos_w * q_prev)
        energy = torch.sqrt(p_state.square() + q_state.square() + 1e-6)
        analog = torch.tanh(p_state)

        if self.phase_gate:
            phase_gate = torch.sigmoid(
                self.phase_scale.view(1, self.branches, 1) * (drive * p_state)
                + self.phase_bias.view(1, self.branches, 1)
            )
        else:
            phase_gate = torch.ones_like(p_state)

        if self.goldilocks:
            center = 0.4 + torch.nn.functional.softplus(self.bump_center_raw).view(1, self.branches, 1)
            width = 1.0 + torch.nn.functional.softplus(self.bump_width_raw).view(1, self.branches, 1)
            gold = torch.exp(-((energy - center) / width) ** 2)
        else:
            gold = torch.ones_like(p_state)

        if self.apical_selective_gate and apical_gate_input is not None:
            apical_gate = torch.sigmoid(
                self.apical_gate_scale.view(1, self.branches, 1) * apical_gate_input
                + self.apical_gate_bias.view(1, self.branches, 1)
            )
        else:
            apical_gate = torch.ones_like(p_state)

        selective_gate = phase_gate * gold * apical_gate
        selective = selective_gate * analog
        mix = torch.sigmoid(self.coincidence_mix_raw).view(1, self.branches, 1)
        branch_outputs = analog + mix * selective

        if self.router_scale is not None and self.router_bias is not None and self.router_floor_raw is not None:
            branch_salience = selective_gate.mean(dim=-1)
            branch_router = torch.sigmoid(self.router_scale * branch_salience + self.router_bias)
            router_floor = torch.sigmoid(self.router_floor_raw)
            branch_gain = router_floor + (1.0 - router_floor) * branch_router
        else:
            branch_router = torch.ones(x_t.shape[0], self.branches, device=x_t.device, dtype=x_t.dtype)
            branch_gain = branch_router
        branch_outputs = branch_outputs * branch_gain.unsqueeze(-1)

        pre_soma = self.residual(h_prev) + torch.einsum("bki,koi->bo", branch_outputs, self.soma_weight)

        adapt_decay = 0.70 + 0.29 * torch.sigmoid(self.adapt_decay_raw)
        adapt_scale = 0.20 * torch.sigmoid(self.adapt_scale_raw)
        adapt = adapt_decay * adapt_prev + adapt_scale * h_prev.abs()
        h = torch.tanh(self.norm(pre_soma - adapt))

        effective_gate = selective_gate * branch_gain.unsqueeze(-1)
        if self.phase_gate or self.goldilocks or self.branch_router:
            active_fraction = (effective_gate > 0.5).float().mean()
            event_rate = effective_gate.mean()
        else:
            active_fraction = effective_gate.new_tensor(1.0)
            event_rate = effective_gate.new_tensor(1.0)

        aux = {
            "event_rate": event_rate,
            "active_fraction": active_fraction,
        }
        if self.branch_router:
            aux["router_sparsity"] = 1.0 - branch_gain.mean()
            aux["coherence"] = branch_router.max(dim=-1).values.mean()
        new_state = (h, p_state, q_state, adapt)
        return h, new_state, aux


class HybridRDNSequenceModel(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        branches: int = 3,
        embedding_size: int | None = None,
        phase_gate: bool = True,
        goldilocks: bool = True,
        apical_size: int = 0,
        apical_selective_gate: bool = False,
        branch_periods: list[float] | None = None,
        branch_router: bool = True,
    ) -> None:
        super().__init__()
        self.embedding = None
        if embedding_size is not None:
            self.embedding = nn.Embedding(input_size, embedding_size)
            input_dim = embedding_size
        else:
            input_dim = input_size

        self.cell = HybridRDNCell(
            input_size=input_dim,
            hidden_size=hidden_size,
            branches=branches,
            phase_gate=phase_gate,
            goldilocks=goldilocks,
            apical_size=apical_size,
            apical_selective_gate=apical_selective_gate,
            branch_periods=branch_periods,
            branch_router=branch_router,
        )
        self.readout = nn.Linear(hidden_size, output_size)
        self.apical_size = apical_size

    def forward(self, x: Tensor, apical: Tensor | None = None) -> dict[str, Tensor]:
        if self.embedding is not None:
            x = self.embedding(x)

        batch, seq_len, _ = x.shape
        state = self.cell.init_state(batch, x.device)
        outputs: list[Tensor] = []
        hidden_states: list[Tensor] = []
        event_accumulator = x.new_tensor(0.0)
        active_accumulator = x.new_tensor(0.0)
        router_sparsity_accumulator = x.new_tensor(0.0)
        coherence_accumulator = x.new_tensor(0.0)
        has_router_metric = False
        has_coherence_metric = False

        for step in range(seq_len):
            apical_t = None if apical is None else apical[:, step]
            h_t, state, aux = self.cell(x[:, step], state, apical_t=apical_t)
            hidden_states.append(h_t)
            outputs.append(self.readout(h_t))
            event_accumulator = event_accumulator + aux["event_rate"]
            active_accumulator = active_accumulator + aux["active_fraction"]
            if "router_sparsity" in aux:
                router_sparsity_accumulator = router_sparsity_accumulator + aux["router_sparsity"]
                has_router_metric = True
            if "coherence" in aux:
                coherence_accumulator = coherence_accumulator + aux["coherence"]
                has_coherence_metric = True

        output = {
            "predictions": torch.stack(outputs, dim=1),
            "sequence_features": torch.stack(hidden_states, dim=1),
            "event_rate": event_accumulator / seq_len,
            "active_fraction": active_accumulator / seq_len,
        }
        if has_router_metric:
            output["router_sparsity"] = router_sparsity_accumulator / seq_len
        if has_coherence_metric:
            output["coherence"] = coherence_accumulator / seq_len
        return output


class GRUSequenceModel(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        embedding_size: int | None = None,
    ) -> None:
        super().__init__()
        self.embedding = None
        if embedding_size is not None:
            self.embedding = nn.Embedding(input_size, embedding_size)
            input_dim = embedding_size
        else:
            input_dim = input_size

        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, x: Tensor, apical: Tensor | None = None) -> dict[str, Tensor]:
        del apical
        if self.embedding is not None:
            x = self.embedding(x)
        hidden, _ = self.gru(x)
        return {
            "predictions": self.readout(hidden),
            "sequence_features": hidden,
            "event_rate": hidden.new_tensor(1.0),
            "active_fraction": hidden.new_tensor(1.0),
        }
