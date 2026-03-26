from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_resonant_sequence_data(
    n_samples: int,
    seq_len: int = 64,
    obs_len: int = 24,
    noise_std: float = 0.08,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Sparse burst benchmark with phase-coded memories and surprise-triggered branch switching."""
    freq_bank = torch.tensor([0.11 * math.pi, 0.17 * math.pi, 0.23 * math.pi, 0.29 * math.pi], dtype=torch.float32)
    xs = torch.zeros(n_samples, seq_len, 6, dtype=torch.float32)
    ys = torch.zeros(n_samples, dtype=torch.float32)
    burst_len = max(6, seq_len // 8)
    burst_a_start = 4
    burst_b_start = min(seq_len // 3, burst_a_start + burst_len + 4)
    probe_start = seq_len - burst_len - 4
    switch_min = min(seq_len - 10, obs_len + 8)
    switch_max = max(switch_min, probe_start - 6)

    for idx in range(n_samples):
        perm = torch.randperm(len(freq_bank))
        omega_a = freq_bank[perm[0]]
        omega_b = freq_bank[perm[1]]
        phase_a = torch.rand(1).item() * 2.0 * math.pi
        phase_b = torch.rand(1).item() * 2.0 * math.pi
        phase_match = random.choice([True, False])
        selected = random.choice([0, 1])
        selected_for_probe = selected
        xs[idx, obs_len - 1, 4] = 1.0 if selected == 0 else -1.0

        local_t = torch.arange(burst_len, dtype=torch.float32)
        wave_a = torch.stack(
            [
                torch.sin(omega_a * local_t + phase_a),
                torch.cos(omega_a * local_t + phase_a),
            ],
            dim=-1,
        )
        wave_b = torch.stack(
            [
                torch.sin(omega_b * local_t + phase_b),
                torch.cos(omega_b * local_t + phase_b),
            ],
            dim=-1,
        )
        xs[idx, burst_a_start : burst_a_start + burst_len, 0:2] = wave_a
        xs[idx, burst_b_start : burst_b_start + burst_len, 2:4] = wave_b

        if random.random() < 0.5 and switch_min < probe_start:
            switch_t = random.randint(switch_min, switch_max)
            xs[idx, switch_t, 5] = 1.0
            selected_for_probe = 1 - selected_for_probe

        if selected_for_probe == 0:
            positive_probe = wave_a.clone()
            negative_probe = torch.stack(
                [
                    torch.sin(omega_b * local_t + phase_b + (math.pi / 2.0)),
                    torch.cos(omega_b * local_t + phase_b + (math.pi / 2.0)),
                ],
                dim=-1,
            )
        else:
            positive_probe = wave_b.clone()
            negative_probe = torch.stack(
                [
                    torch.sin(omega_a * local_t + phase_a + (math.pi / 2.0)),
                    torch.cos(omega_a * local_t + phase_a + (math.pi / 2.0)),
                ],
                dim=-1,
            )

        probe_wave = positive_probe if phase_match else negative_probe
        xs[idx, probe_start : probe_start + burst_len, 0:2] += probe_wave
        xs[idx, :, 0:4] += noise_std * torch.randn(seq_len, 4)
        ys[idx] = 1.0 if phase_match else 0.0

    return xs.to(device), ys.to(device)


class GRUBaseline(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_size: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        out, _ = self.gru(x)
        logits = self.head(out[:, -1]).squeeze(-1)
        return {
            "logits": logits,
            "event_rate": x.new_tensor(1.0),
            "active_fraction": x.new_tensor(1.0),
        }


class ResonatorBank(nn.Module):
    def __init__(self, input_dim: int, n_resonators: int) -> None:
        super().__init__()
        self.n_resonators = n_resonators
        self.in_proj = nn.Linear(input_dim, n_resonators * 2)
        self.logit_decay = nn.Parameter(torch.zeros(n_resonators))
        base_omega = torch.linspace(0.07 * math.pi, 0.31 * math.pi, n_resonators)
        self.raw_omega = nn.Parameter(torch.atanh((base_omega / math.pi) * 1.8 - 0.9))

    def step(self, x_t: Tensor, z_prev: Tensor) -> Tensor:
        batch = x_t.shape[0]
        drive = self.in_proj(x_t).view(batch, self.n_resonators, 2)
        decay = 0.80 + 0.19 * torch.sigmoid(self.logit_decay)
        omega = math.pi * torch.sigmoid(self.raw_omega)
        cos = torch.cos(omega).view(1, self.n_resonators)
        sin = torch.sin(omega).view(1, self.n_resonators)
        zr = z_prev[..., 0]
        zi = z_prev[..., 1]
        rot_r = cos * zr - sin * zi
        rot_i = sin * zr + cos * zi
        rotated = torch.stack([rot_r, rot_i], dim=-1)
        return decay.view(1, self.n_resonators, 1) * rotated + drive


class OscillatorRNN(nn.Module):
    def __init__(self, input_dim: int = 6, n_resonators: int = 12) -> None:
        super().__init__()
        self.bank = ResonatorBank(input_dim, n_resonators)
        self.head = nn.Sequential(
            nn.LayerNorm(n_resonators * 3),
            nn.Linear(n_resonators * 3, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        batch, seq_len, _ = x.shape
        z = x.new_zeros(batch, self.bank.n_resonators, 2)
        for step in range(seq_len):
            z = self.bank.step(x[:, step], z)
        amp = torch.sqrt((z**2).sum(dim=-1) + 1e-6)
        feat = torch.cat([z.reshape(batch, -1), amp], dim=-1)
        logits = self.head(feat).squeeze(-1)
        return {
            "logits": logits,
            "event_rate": x.new_tensor(1.0),
            "active_fraction": x.new_tensor(1.0),
        }


class PhaseGatedDendriticResonator(nn.Module):
    """
    Novel moonshot cell:
    - multiple dendritic branches with frequency-selective resonators
    - branch-local plateau memory
    - phase-sensitive sparse gating
    - soft branch competition at the soma
    """

    def __init__(self, input_dim: int = 6, branches: int = 4, resonators_per_branch: int = 4, plateau_dim: int = 6) -> None:
        super().__init__()
        self.branches = branches
        self.resonators_per_branch = resonators_per_branch
        self.plateau_dim = plateau_dim

        self.in_proj = nn.Linear(input_dim, branches * resonators_per_branch * 2)
        self.branch_drive = nn.Linear(input_dim, branches * 2)
        self.logit_decay = nn.Parameter(torch.zeros(branches, resonators_per_branch))
        base = torch.linspace(0.06 * math.pi, 0.33 * math.pi, branches * resonators_per_branch).view(branches, resonators_per_branch)
        self.raw_omega = nn.Parameter(torch.atanh((base / math.pi) * 1.8 - 0.9))
        self.threshold = nn.Parameter(torch.full((branches,), 0.55))
        self.gate_scale = nn.Parameter(torch.full((branches,), 4.0))
        self.align_scale = nn.Parameter(torch.full((branches,), 1.5))
        self.plateau_decay = nn.Parameter(torch.full((branches,), 0.92))
        branch_state_dim = resonators_per_branch * 2 + input_dim
        self.branch_summary = nn.Linear(branch_state_dim, plateau_dim)
        self.soma_score = nn.Linear(plateau_dim + 3, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(branches * (plateau_dim + 3)),
            nn.Linear(branches * (plateau_dim + 3), 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        batch, seq_len, input_dim = x.shape
        z = x.new_zeros(batch, self.branches, self.resonators_per_branch, 2)
        plateau = x.new_zeros(batch, self.branches, self.plateau_dim)
        event_accumulator = x.new_tensor(0.0)
        active_accumulator = x.new_tensor(0.0)

        for step in range(seq_len):
            x_t = x[:, step]
            drive = self.in_proj(x_t).view(batch, self.branches, self.resonators_per_branch, 2)
            raw_branch_drive = self.branch_drive(x_t).view(batch, self.branches, 2)

            decay = 0.82 + 0.17 * torch.sigmoid(self.logit_decay)
            omega = math.pi * torch.sigmoid(self.raw_omega)
            cos = torch.cos(omega).view(1, self.branches, self.resonators_per_branch)
            sin = torch.sin(omega).view(1, self.branches, self.resonators_per_branch)

            zr = z[..., 0]
            zi = z[..., 1]
            rot_r = cos * zr - sin * zi
            rot_i = sin * zr + cos * zi
            rotated = torch.stack([rot_r, rot_i], dim=-1)
            z = decay.view(1, self.branches, self.resonators_per_branch, 1) * rotated + drive

            amp = torch.sqrt((z**2).sum(dim=-1) + 1e-6)
            branch_power = amp.mean(dim=-1)

            branch_phase = z.mean(dim=2)
            branch_phase_norm = torch.sqrt((branch_phase**2).sum(dim=-1) + 1e-6)
            drive_norm = torch.sqrt((raw_branch_drive**2).sum(dim=-1) + 1e-6)
            alignment = (branch_phase * raw_branch_drive).sum(dim=-1) / (branch_phase_norm * drive_norm + 1e-6)

            gate_logits = (
                self.gate_scale.view(1, self.branches) * (branch_power - self.threshold.view(1, self.branches))
                + self.align_scale.view(1, self.branches) * alignment
            )
            gate = torch.sigmoid(gate_logits)
            hard_active = (gate > 0.5).float()
            event_accumulator = event_accumulator + gate.mean()
            active_accumulator = active_accumulator + hard_active.mean()

            branch_state = torch.cat(
                [
                    z.reshape(batch, self.branches, self.resonators_per_branch * 2),
                    x_t.unsqueeze(1).expand(-1, self.branches, -1),
                ],
                dim=-1,
            )
            branch_update = torch.tanh(self.branch_summary(branch_state))
            plateau = self.plateau_decay.view(1, self.branches, 1) * plateau + gate.unsqueeze(-1) * branch_update

        branch_phase = z.mean(dim=2)
        branch_power = torch.sqrt((z**2).sum(dim=-1) + 1e-6).mean(dim=-1, keepdim=True)
        branch_stats = torch.cat([plateau, branch_phase, branch_power], dim=-1)
        soma_logits = self.soma_score(branch_stats).squeeze(-1)
        soma_weights = torch.softmax(soma_logits, dim=-1).unsqueeze(-1)
        weighted = branch_stats * soma_weights
        feat = weighted.reshape(batch, -1)
        logits = self.head(feat).squeeze(-1)
        return {
            "logits": logits,
            "event_rate": event_accumulator / seq_len,
            "active_fraction": active_accumulator / seq_len,
        }


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    event_rate: float
    active_fraction: float


@dataclass
class RunSummary:
    model: str
    seed: int
    train_size: int
    val_size: int
    test_size: int
    seq_len: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    event_rate: float
    active_fraction: float
    energy_adjusted_accuracy: float
    epochs: list[EpochMetrics]
    runtime_sec: float


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str) -> nn.Module:
    if name == "gru":
        return GRUBaseline()
    if name == "oscillator":
        return OscillatorRNN()
    if name == "pgdr":
        return PhaseGatedDendriticResonator()
    raise ValueError(f"Unknown model: {name}")


def evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0
    total_event = 0.0
    total_active = 0.0
    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            output = model(xb)
            logits = output["logits"]
            loss = criterion(logits, yb)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            batch_size = xb.shape[0]
            total_loss += loss.item() * batch_size
            total_correct += (preds == yb).float().sum().item()
            total_event += float(output["event_rate"].item()) * batch_size
            total_active += float(output["active_fraction"].item()) * batch_size
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "event_rate": total_event / total_examples,
        "active_fraction": total_active / total_examples,
    }


def train_once(
    model_name: str,
    seed: int,
    output_dir: Path,
    device: str,
    train_size: int = 2048,
    val_size: int = 512,
    test_size: int = 512,
    seq_len: int = 64,
    batch_size: int = 128,
    epochs: int = 14,
    lr: float = 3e-3,
) -> RunSummary:
    set_seed(seed)
    x_train, y_train = generate_resonant_sequence_data(train_size, seq_len=seq_len, device=device)
    x_val, y_val = generate_resonant_sequence_data(val_size, seq_len=seq_len, device=device)
    x_test, y_test = generate_resonant_sequence_data(test_size, seq_len=seq_len, device=device)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)

    model = build_model(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    history: list[EpochMetrics] = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_examples = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(xb)
            loss = criterion(output["logits"], yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_size_actual = xb.shape[0]
            total_train_loss += loss.item() * batch_size_actual
            total_examples += batch_size_actual

        val_metrics = evaluate_model(model, val_loader, device)
        epoch_metrics = EpochMetrics(
            epoch=epoch,
            train_loss=total_train_loss / total_examples,
            val_loss=val_metrics["loss"],
            val_accuracy=val_metrics["accuracy"],
            event_rate=val_metrics["event_rate"],
            active_fraction=val_metrics["active_fraction"],
        )
        history.append(epoch_metrics)
        if best_metrics is None or val_metrics["accuracy"] > best_metrics["accuracy"]:
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    assert best_state is not None
    assert best_metrics is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, test_loader, device)
    runtime = time.perf_counter() - start

    energy_adjusted_accuracy = test_metrics["accuracy"] / max(0.10, test_metrics["active_fraction"])
    summary = RunSummary(
        model=model_name,
        seed=seed,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seq_len=seq_len,
        params=count_params(model),
        best_epoch=best_epoch,
        val_loss=best_metrics["loss"],
        val_accuracy=best_metrics["accuracy"],
        test_loss=test_metrics["loss"],
        test_accuracy=test_metrics["accuracy"],
        event_rate=test_metrics["event_rate"],
        active_fraction=test_metrics["active_fraction"],
        energy_adjusted_accuracy=energy_adjusted_accuracy,
        epochs=history,
        runtime_sec=runtime,
    )

    run_path = output_dir / f"{model_name}_seed{seed}.json"
    run_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def aggregate_runs(runs: list[RunSummary]) -> dict[str, Any]:
    keys = [
        "val_accuracy",
        "test_accuracy",
        "val_loss",
        "test_loss",
        "event_rate",
        "active_fraction",
        "energy_adjusted_accuracy",
        "runtime_sec",
    ]
    aggregate: dict[str, Any] = {
        "model": runs[0].model,
        "params": runs[0].params,
        "seeds": [run.seed for run in runs],
        "runs": [asdict(run) for run in runs],
    }
    for key in keys:
        values = torch.tensor([float(getattr(run, key)) for run in runs], dtype=torch.float32)
        aggregate[f"mean_{key}"] = float(values.mean().item())
        aggregate[f"std_{key}"] = float(values.std(unbiased=False).item())
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gru", "oscillator", "pgdr"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_aggregates: list[dict[str, Any]] = []
    for model_name in args.models:
        runs = []
        for seed in args.seeds:
            run = train_once(
                model_name=model_name,
                seed=seed,
                output_dir=output_dir,
                device=args.device,
                train_size=args.train_size,
                val_size=args.val_size,
                test_size=args.test_size,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
            )
            runs.append(run)
        all_aggregates.append(aggregate_runs(runs))

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(all_aggregates, indent=2), encoding="utf-8")
    print(json.dumps(all_aggregates, indent=2))


if __name__ == "__main__":
    main()
