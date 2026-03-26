from pathlib import Path
import json
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = ROOT.parent / "shared_benchmark"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cgwp_model import CGWPNeuron, build_branch_mask, generate_cgwp_data


def test_dataset_shapes() -> None:
    x, context, y = generate_cgwp_data(8, seq_len=32)
    assert x.shape == (8, 32, 6)
    assert context.shape == (8, 2)
    assert y.shape == (8,)
    assert torch.all((y == 0.0) | (y == 1.0))


def test_forward_pass() -> None:
    x, context, _ = generate_cgwp_data(4, seq_len=32)
    model = CGWPNeuron()
    out = model(x, context, return_sequence_features=True)
    assert out["logits"].shape == (4,)
    assert out["sequence_features"].shape == (4, 32, 8)
    assert 0.0 <= float(out["active_fraction"]) <= 1.0
    assert 0.0 <= float(out["coherence"]) <= 1.0
    assert 0.0 <= float(out["mask_sparsity"]) <= 1.0


def test_locked_mask_shape() -> None:
    mask = build_branch_mask(4)
    assert mask.shape == (6, 4)
    assert torch.all(mask.sum(dim=-1) >= 2.0)


def test_competition_and_duty_cycle_reduce_diffuse_activation() -> None:
    x = torch.full((2, 24, 6), 0.40)
    context = torch.zeros(2, 2)
    diffuse = CGWPNeuron(delay_steps=(1, 3), phase_modulation=True, branch_competition=False, duty_cycle_calibration=False)
    selective = CGWPNeuron(delay_steps=(1, 3), phase_modulation=True, branch_competition=True, duty_cycle_calibration=True)

    for model in (diffuse, selective):
        with torch.no_grad():
            model.gain_logits.fill_(0.5)
            model.lambda_u.fill_(0.0)
            model.theta_lo.fill_(0.2)
            model.theta_hi.fill_(0.9)
            model.alpha.fill_(10.0)
            model.gamma.fill_(0.95)
            model.context_proj.weight.zero_()
            model.context_proj.bias.fill_(6.0)
            model.reset_proj.weight.zero_()
            model.reset_proj.bias.zero_()
            model.reset_bias.fill_(-8.0)
            model.branch_weight.fill_(1.0)
            model.theta_s.zero_()
            model.soma_scale.fill_(1.0)
            model.duty_cycle_scale.fill_(10.0)
            model.duty_cycle_bias.fill_(-2.0)
            model.duty_cycle_mix.fill_(-2.0)
            if model.delay_logits is not None:
                model.delay_logits.zero_()
                model.coincidence_scale.fill_(1.0)
                model.window_mix_logit.fill_(-0.2)
            if model.competition_scale is not None:
                model.competition_scale.fill_(12.0)
                model.competition_bias.fill_(-1.5)

    diffuse_out = diffuse(x, context)
    selective_out = selective(x, context)
    assert float(selective_out["active_fraction"]) < float(diffuse_out["active_fraction"])
    assert float(selective_out["coherence"]) < float(diffuse_out["coherence"])


def test_cli_runs(tmp_path: Path) -> None:
    output_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        str(ROOT / "cgwp_benchmark.py"),
        "--models",
        "cgwp",
        "--dataset",
        "locked_shared",
        "--variant",
        "base",
        "--seeds",
        "0",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--device",
        "cpu",
        "--shared-benchmark-dir",
        str(BENCHMARK_ROOT),
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
