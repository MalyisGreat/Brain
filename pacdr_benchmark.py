from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from resonant_moonshot import GRUBaseline, PhaseGatedDendriticResonator, set_seed
from shared_benchmark import BenchmarkRunConfig, BenchmarkRunSummary, default_forward, run_binary_benchmark


def _inverse_sigmoid_range(value: float, low: float, high: float) -> Tensor:
    scaled = (value - low) / max(high - low, 1.0e-6)
    scaled = min(max(scaled, 1.0e-4), 1.0 - 1.0e-4)
    return torch.tensor(math.log(scaled / (1.0 - scaled)), dtype=torch.float32)


def generate_nested_pac_data(
    n_samples: int,
    seq_len: int = 128,
    preferred_interval: int = 4,
    wrong_interval: int = 7,
    slow_period: int = 32,
    phase_width: float = 0.42,
    noise_std: float = 0.03,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    """
    Positive samples:
    - a fast pulse pair occurs with the preferred interval
    - both pulses land inside the preferred slow-phase window

    Negative samples violate either interval or slow phase.
    """
    xs = torch.zeros(n_samples, seq_len, 4, dtype=torch.float32)
    ys = torch.zeros(n_samples, dtype=torch.float32)
    base_t = torch.arange(seq_len, dtype=torch.float32)

    def valid_starts(mask: Tensor, interval: int) -> list[int]:
        out: list[int] = []
        for t in range(seq_len - interval):
            if bool(mask[t]) and bool(mask[t + interval]):
                out.append(t)
        return out

    for idx in range(n_samples):
        phase_offset = random.random() * 2.0 * math.pi
        slow_phase = (2.0 * math.pi * base_t / float(slow_period)) + phase_offset
        slow_sin = torch.sin(slow_phase)
        slow_cos = torch.cos(slow_phase)
        xs[idx, :, 1] = slow_sin
        xs[idx, :, 2] = slow_cos

        preferred_mask = slow_cos > math.cos(phase_width)
        anti_mask = slow_cos < -math.cos(phase_width)
        label = float(random.choice([0, 1]))
        ys[idx] = label

        if label > 0.5:
            interval = preferred_interval
            starts = valid_starts(preferred_mask, interval)
        else:
            if random.random() < 0.5:
                interval = preferred_interval
                starts = valid_starts(anti_mask, interval)
            else:
                interval = wrong_interval
                starts = valid_starts(preferred_mask, interval)

        if not starts:
            fallback_mask = preferred_mask if label > 0.5 else anti_mask
            starts = valid_starts(fallback_mask, preferred_interval)
        if not starts:
            starts = [seq_len // 4]

        start = random.choice(starts)
        xs[idx, start, 0] = 1.0
        xs[idx, min(seq_len - 1, start + interval), 0] = 1.0

        # Distractor pair on a separate channel to force temporal selectivity.
        distractor_interval = random.choice([2, 6, 9])
        distractor_mask = anti_mask if label > 0.5 else preferred_mask
        distractor_starts = valid_starts(distractor_mask, distractor_interval)
        if distractor_starts:
            d_start = random.choice(distractor_starts)
            xs[idx, d_start, 3] = 1.0
            xs[idx, min(seq_len - 1, d_start + distractor_interval), 3] = 1.0

        xs[idx] += noise_std * torch.randn(seq_len, 4)

    return xs.to(device), ys.to(device)


class PACDRClassifier(nn.Module):
    """
    PAC-DR: phase-amplitude-coupled dendritic resonator.

    - basal branches: fast resonators over feedforward pulse channels
    - apical compartment: slow contextual oscillator over sin/cos inputs
    - soma: gated coincidence accumulator with sparse event emission
    """

    def __init__(
        self,
        ff_dim: int = 2,
        fb_dim: int = 2,
        branches: int = 4,
        phase_power: float = 2.0,
        spike_sharpness: float = 8.0,
        context_dim: int = 0,
        phase_floor: float = 0.02,
        target_event_rate: float = 0.06,
        homeostasis_gain: float = 0.70,
    ) -> None:
        super().__init__()
        self.branches = branches
        self.ff_proj = nn.Linear(ff_dim, branches * 2)
        self.fb_proj = nn.Linear(fb_dim, 2)
        self.logit_rho = nn.Parameter(torch.zeros(branches))
        branch_intervals = torch.tensor([4.0, 7.0, 12.0, 16.0], dtype=torch.float32)
        init_omega = (2.0 * math.pi / branch_intervals).clamp(0.05, math.pi - 0.05)
        self.raw_omega = nn.Parameter(torch.atanh((init_omega / math.pi) * 1.8 - 0.9))
        self.raw_theta = nn.Parameter(_inverse_sigmoid_range(0.42, 0.10, 1.10).repeat(branches))
        self.alpha = nn.Parameter(torch.full((branches,), 1.0))
        self.coincidence_gain = nn.Parameter(torch.tensor(0.18))

        self.logit_rho_c = nn.Parameter(torch.tensor(0.0))
        slow_init = 2.0 * math.pi / 32.0
        self.raw_omega_c = nn.Parameter(torch.atanh((torch.tensor(slow_init / math.pi) * 1.8 - 0.9)))
        self.phase_offset = nn.Parameter(torch.tensor(0.0))
        self.phase_power = phase_power
        self.phase_floor = phase_floor
        self.target_event_rate = target_event_rate
        self.homeostasis_gain = homeostasis_gain
        self.raw_phase_gain = nn.Parameter(_inverse_sigmoid_range(2.4, 1.0, 8.0))
        self.branch_competition = nn.Parameter(torch.tensor(0.35))

        self.raw_lambda_u = nn.Parameter(_inverse_sigmoid_range(0.76, 0.55, 0.98))
        self.raw_beta = nn.Parameter(_inverse_sigmoid_range(0.42, 0.05, 0.85))
        self.raw_threshold = nn.Parameter(_inverse_sigmoid_range(0.68, 0.10, 1.10))
        self.spike_sharpness = spike_sharpness
        self.readout = nn.Linear(6, 1)
        if context_dim > 0:
            self.context_proj = nn.Linear(context_dim, branches)
        else:
            self.context_proj = None

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        return_sequence_features: bool = False,
    ) -> dict[str, Tensor]:
        ff = x[..., [0, 3]]
        fb = x[..., [1, 2]]
        batch, seq_len, _ = x.shape
        if context is not None and self.context_proj is not None:
            context_gate = torch.tanh(self.context_proj(context))
            branch_context = 1.0 + 0.25 * context_gate
            context_gate_scale = branch_context.mean(dim=-1)
        else:
            branch_context = x.new_ones(batch, self.branches)
            context_gate_scale = x.new_ones(batch)

        z = x.new_zeros(batch, self.branches, 2)
        c = x.new_zeros(batch, 2)
        u = x.new_zeros(batch)
        s_prev = x.new_zeros(batch)
        running_event_rate = x.new_full((batch,), self.target_event_rate)

        spike_mean = x.new_zeros(batch)
        gate_mean = x.new_zeros(batch)
        amp_mean = x.new_zeros(batch)
        gated_evidence_mean = x.new_zeros(batch)
        active_mean = x.new_zeros(batch)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None

        rho = 0.75 + 0.23 * torch.sigmoid(self.logit_rho)
        omega = math.pi * torch.sigmoid(self.raw_omega)
        rho_c = 0.85 + 0.14 * torch.sigmoid(self.logit_rho_c)
        omega_c = math.pi * torch.sigmoid(self.raw_omega_c)
        theta = 0.10 + 1.00 * torch.sigmoid(self.raw_theta)
        alpha = 0.20 + 1.20 * torch.sigmoid(self.alpha)
        coincidence_gain = 0.35 * torch.sigmoid(self.coincidence_gain)
        phase_gain = 1.0 + 7.0 * torch.sigmoid(self.raw_phase_gain)
        competition = 0.05 + 0.45 * torch.sigmoid(self.branch_competition)
        lambda_u = 0.55 + 0.43 * torch.sigmoid(self.raw_lambda_u)
        beta = 0.05 + 0.80 * torch.sigmoid(self.raw_beta)
        threshold = 0.10 + 1.00 * torch.sigmoid(self.raw_threshold)

        for step in range(seq_len):
            ff_t = ff[:, step]
            fb_t = fb[:, step]
            drive = self.ff_proj(ff_t).view(batch, self.branches, 2)

            cos = torch.cos(omega).view(1, self.branches)
            sin = torch.sin(omega).view(1, self.branches)
            zr = z[..., 0]
            zi = z[..., 1]
            z = torch.stack([cos * zr - sin * zi, sin * zr + cos * zi], dim=-1)
            z = rho.view(1, self.branches, 1) * z + drive

            amp = torch.sqrt((z**2).sum(dim=-1) + 1e-6)
            a = torch.nn.functional.softplus(amp - theta.view(1, self.branches))
            a = a / (1.0 + competition * a.mean(dim=-1, keepdim=True))

            c_drive = self.fb_proj(fb_t)
            c_cos = torch.cos(omega_c)
            c_sin = torch.sin(omega_c)
            c = torch.stack(
                [
                    c_cos * c[:, 0] - c_sin * c[:, 1],
                    c_sin * c[:, 0] + c_cos * c[:, 1],
                ],
                dim=-1,
            )
            c = rho_c * c + c_drive

            phi = torch.atan2(c[:, 1], c[:, 0])
            phase_alignment = torch.cos(phi - self.phase_offset)
            phase_gate = torch.sigmoid(phase_gain * phase_alignment).pow(self.phase_power)
            gate = self.phase_floor + (1.0 - self.phase_floor) * phase_gate
            gate = gate * torch.clamp(1.0 + 0.25 * torch.tanh(context_gate_scale - 1.0), min=0.80, max=1.20)

            branch_evidence = alpha.view(1, self.branches) * branch_context * a
            sum_a = branch_evidence.mean(dim=-1)
            pairwise_numer = 0.5 * ((branch_evidence.sum(dim=-1) ** 2) - (branch_evidence**2).sum(dim=-1))
            pairwise = pairwise_numer / max(self.branches * max(self.branches - 1, 1), 1)
            gated_evidence = gate * (sum_a + coincidence_gain * pairwise)

            u = lambda_u * u + gated_evidence - beta * s_prev
            homeostatic_bias = self.homeostasis_gain * (self.target_event_rate - running_event_rate)
            s = torch.sigmoid(self.spike_sharpness * (u + homeostatic_bias - threshold))

            spike_mean = spike_mean + s
            gate_mean = gate_mean + gate
            amp_mean = amp_mean + a.mean(dim=-1)
            gated_evidence_mean = gated_evidence_mean + gated_evidence
            active_mean = active_mean + (s > 0.5).float()
            if sequence_features is not None:
                step_feature = torch.cat(
                    [
                        a,
                        gate.unsqueeze(-1),
                        gated_evidence.unsqueeze(-1),
                        u.unsqueeze(-1),
                        s.unsqueeze(-1),
                        context_gate_scale.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                sequence_features.append(step_feature)
            s_prev = s
            running_event_rate = 0.92 * running_event_rate + 0.08 * s.detach()

        features = torch.stack(
            [
                spike_mean / seq_len,
                gate_mean / seq_len,
                amp_mean / seq_len,
                gated_evidence_mean / seq_len,
                u,
                s_prev,
            ],
            dim=-1,
        )
        logits = self.readout(features).squeeze(-1)
        output = {
            "logits": logits,
            "event_rate": (spike_mean / seq_len).mean(),
            "active_fraction": (active_mean / seq_len).mean(),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        return output


@dataclass
class RunSummary:
    model: str
    seed: int
    params: int
    best_epoch: int
    val_loss: float
    val_accuracy: float
    test_loss: float
    test_accuracy: float
    event_rate: float
    active_fraction: float
    energy_adjusted_accuracy: float
    runtime_sec: float


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pacdr_rate_penalty(rate: Tensor, *, target: float = 0.08, scale: float = 0.01) -> Tensor:
    return scale * torch.square(rate - target)


def build_model(name: str, context_dim: int = 0) -> nn.Module:
    if name == "gru":
        return GRUBaseline(input_dim=4, hidden_size=20)
    if name == "pgdr":
        return PhaseGatedDendriticResonator(input_dim=4, branches=4, resonators_per_branch=3, plateau_dim=5)
    if name == "pacdr":
        return PACDRClassifier(context_dim=context_dim)
    raise ValueError(name)


def evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_examples = 0
    total_loss = 0.0
    total_correct = 0.0
    total_event = 0.0
    total_active = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            logits = out["logits"]
            loss = criterion(logits, yb)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            batch = xb.shape[0]
            total_examples += batch
            total_loss += loss.item() * batch
            total_correct += (preds == yb).float().sum().item()
            total_event += float(out["event_rate"].item()) * batch
            total_active += float(out["active_fraction"].item()) * batch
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
    train_size: int = 1024,
    val_size: int = 256,
    test_size: int = 256,
    seq_len: int = 128,
    batch_size: int = 128,
    epochs: int = 16,
    lr: float = 3e-3,
) -> RunSummary:
    set_seed(seed)
    x_train, y_train = generate_nested_pac_data(train_size, seq_len=seq_len, device=device)
    x_val, y_val = generate_nested_pac_data(val_size, seq_len=seq_len, device=device)
    x_test, y_test = generate_nested_pac_data(test_size, seq_len=seq_len, device=device)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)
    model = build_model(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    best_state: dict[str, Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out["logits"], yb)
            if model_name == "pacdr":
                loss = loss + pacdr_rate_penalty(out["event_rate"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate_model(model, val_loader, device)
        if best_metrics is None or val_metrics["accuracy"] > best_metrics["accuracy"]:
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    assert best_state is not None
    assert best_metrics is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, test_loader, device)
    runtime_sec = time.perf_counter() - start
    summary = RunSummary(
        model=model_name,
        seed=seed,
        params=count_params(model),
        best_epoch=best_epoch,
        val_loss=best_metrics["loss"],
        val_accuracy=best_metrics["accuracy"],
        test_loss=test_metrics["loss"],
        test_accuracy=test_metrics["accuracy"],
        event_rate=test_metrics["event_rate"],
        active_fraction=test_metrics["active_fraction"],
        energy_adjusted_accuracy=test_metrics["accuracy"] / max(0.10, test_metrics["active_fraction"]),
        runtime_sec=runtime_sec,
    )
    (output_dir / f"{model_name}_seed{seed}.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def aggregate_runs(runs: list[RunSummary]) -> dict[str, Any]:
    metrics = [
        "val_accuracy",
        "test_accuracy",
        "val_loss",
        "test_loss",
        "event_rate",
        "active_fraction",
        "energy_adjusted_accuracy",
        "runtime_sec",
    ]
    out: dict[str, Any] = {
        "model": runs[0].model,
        "params": runs[0].params,
        "seeds": [run.seed for run in runs],
        "runs": [asdict(run) for run in runs],
    }
    for key in metrics:
        values = torch.tensor([float(getattr(run, key)) for run in runs], dtype=torch.float32)
        out[f"mean_{key}"] = float(values.mean().item())
        out[f"std_{key}"] = float(values.std(unbiased=False).item())
    return out


def pacdr_regularizer(output: Tensor | dict[str, Any]) -> float:
    if isinstance(output, dict):
        rate = output.get("event_rate", 0.0)
        if isinstance(rate, Tensor):
            return float(pacdr_rate_penalty(rate.detach().cpu()).item())
        return float(pacdr_rate_penalty(torch.tensor(float(rate))).item())
    return 0.0


def _serialize_bench_summary(summary: BenchmarkRunSummary) -> dict[str, Any]:
    return asdict(summary)


def run_locked_pacdr(
    *,
    seeds: Iterable[int],
    locked_root: Path,
    output_dir: Path | None,
    device: str,
    epochs: int,
    train_batch_size: int,
    eval_batch_size: int,
    lr: float,
    grad_clip: float | None,
    weight_decay: float,
    max_train_batches: int | None,
    max_eval_batches: int | None,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for seed in seeds:
        model = build_model("pacdr", context_dim=3)
        config = BenchmarkRunConfig(
            benchmark_root=locked_root,
            output_dir=output_dir,
            seed=seed,
            device=device,
            epochs=epochs,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip,
            max_train_batches=max_train_batches,
            max_eval_batches=max_eval_batches,
        )
        summary = run_binary_benchmark(
            model,
            config=config,
            forward_fn=default_forward,
            regularizer_fn=pacdr_regularizer,
        )
        summaries.append(_serialize_bench_summary(summary))
    return summaries


def write_locked_summary_file(output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    summary_path = output_dir / "locked_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gru", "pgdr", "pacdr"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output-dir", default="pacdr_results")
    parser.add_argument("--use-locked-benchmark", action="store_true")
    parser.add_argument("--locked-root", default="shared_benchmark")
    parser.add_argument("--locked-epochs", type=int, default=3)
    parser.add_argument("--locked-train-batch-size", type=int, default=32)
    parser.add_argument("--locked-eval-batch-size", type=int, default=64)
    parser.add_argument("--locked-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--locked-max-train-batches", type=int, default=None)
    parser.add_argument("--locked-max-eval-batches", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregates: list[dict[str, Any]] = []

    if args.use_locked_benchmark:
        locked_root = Path(args.locked_root)
        summaries = run_locked_pacdr(
            seeds=args.locked_seeds,
            locked_root=locked_root,
            output_dir=output_dir,
            device=args.device,
            epochs=args.locked_epochs,
            train_batch_size=args.locked_train_batch_size,
            eval_batch_size=args.locked_eval_batch_size,
            lr=args.lr,
            grad_clip=None,
            weight_decay=0.0,
            max_train_batches=args.locked_max_train_batches,
            max_eval_batches=args.locked_max_eval_batches,
        )
        write_locked_summary_file(output_dir, summaries)
        print(json.dumps(summaries, indent=2))
        return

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
        aggregates.append(aggregate_runs(runs))

    (output_dir / "summary.json").write_text(json.dumps(aggregates, indent=2), encoding="utf-8")
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    main()
