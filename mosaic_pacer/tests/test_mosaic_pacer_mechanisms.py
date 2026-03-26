from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mosaic_pacer.mosaic_pacer_model import MosaicPacerSequenceModel, PacerLobe


def test_coherence_calibration_downweights_low_energy_mismatch() -> None:
    lobe = PacerLobe(
        input_size=4,
        context_size=2,
        hidden_size=6,
        workspace_size=6,
        cells_per_lobe=3,
        mask=torch.ones(4),
        base_period=6.0,
    )
    aligned = torch.tensor([1.0, 0.0])
    opposite = torch.tensor([-1.0, 0.0])
    phases = torch.stack(
        [
            aligned.repeat(3).view(3, 2),
            aligned.repeat(3).view(3, 2),
            aligned.repeat(3).view(3, 2),
            opposite.repeat(3).view(3, 2),
        ],
        dim=0,
    ).unsqueeze(0)
    strong_amplitudes = torch.ones(1, 4, 3)
    weak_mismatch_amplitudes = strong_amplitudes.clone()
    weak_mismatch_amplitudes[:, 3] = 0.02

    strong_coherence, strong_reliability = lobe.summarize_coherence(strong_amplitudes, phases)
    weak_coherence, weak_reliability = lobe.summarize_coherence(weak_mismatch_amplitudes, phases)

    assert float(weak_coherence.mean()) > (float(strong_coherence.mean()) + 0.30)
    assert float(weak_reliability.mean()) < float(strong_reliability.mean())


def test_pacer_lobe_drive_ablation_prefers_unmasked_signal() -> None:
    lobe = PacerLobe(
        input_size=4,
        context_size=2,
        hidden_size=6,
        workspace_size=6,
        cells_per_lobe=4,
        mask=torch.tensor([1.0, 1.0, 0.0, 0.0]),
        base_period=6.0,
    )
    with torch.no_grad():
        lobe.proximal_proj.weight.fill_(1.0)
        lobe.proximal_proj.bias.zero_()
        lobe.lateral_proj.weight.zero_()
        lobe.lateral_proj.bias.zero_()
        lobe.apical_proj.weight.zero_()
        lobe.apical_proj.bias.zero_()
        lobe.modulatory_proj.weight.zero_()
        lobe.modulatory_proj.bias.zero_()
        for resonator in (
            lobe.proximal_resonator,
            lobe.lateral_resonator,
            lobe.apical_resonator,
            lobe.modulatory_resonator,
        ):
            resonator.frequency_scale.zero_()
            resonator.damping_logit.zero_()
            resonator.drive_gain.fill_(1.0)
        lobe.coherence_gain.zero_()
        lobe.coherence_bias.zero_()
        lobe.coherence_reliability_gain.zero_()
        lobe.drive_gate_gain.fill_(4.0)
        for layer in lobe.compartment_mixer:
            if hasattr(layer, "weight"):
                layer.weight.zero_()
            if hasattr(layer, "bias"):
                layer.bias.zero_()
        lobe.activity_readout.weight.zero_()
        lobe.activity_readout.weight[0, 0] = 0.60
        lobe.activity_readout.weight[1, 1] = 0.45
        lobe.activity_readout.weight[2, 2] = -0.35
        lobe.activity_readout.weight[3, 3] = 0.55
        lobe.activity_readout.weight[4, 0] = 0.20
        lobe.activity_readout.weight[5, 1] = -0.20
        lobe.activity_readout.bias.zero_()
        lobe.summary_gate.weight.zero_()
        lobe.summary_gate.bias.fill_(4.0)

    context = torch.zeros(1, 2)
    workspace = torch.zeros(1, 6)
    state = lobe.init_state(batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
    front_out, front_metrics, _ = lobe.forward_step(torch.tensor([[1.0, 1.0, 0.0, 0.0]]), context, workspace, state)
    back_out, back_metrics, _ = lobe.forward_step(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), context, workspace, state)

    assert float(front_out.abs().mean()) > (float(back_out.abs().mean()) + 0.10)
    assert float(front_metrics["event_rate"]) > float(back_metrics["event_rate"])
    assert float(front_metrics["coherence_gate"]) > float(back_metrics["coherence_gate"])


def test_route_lobes_prefers_salient_lobe() -> None:
    torch.manual_seed(0)
    model = MosaicPacerSequenceModel(
        input_size=4,
        context_size=3,
        hidden_size=12,
        num_lobes=3,
        cells_per_lobe=6,
        workspace_slots=2,
    )
    with torch.no_grad():
        for layer in model.router:
            if hasattr(layer, "weight"):
                layer.weight.zero_()
            if hasattr(layer, "bias"):
                layer.bias.zero_()
        model.router_gain.fill_(1.0)

    summary = torch.zeros(2, model.hidden_size)
    workspace = torch.zeros(2, model.workspace_slots, model.hidden_size)
    context = torch.zeros(2, model.context_size)
    equal_stack = torch.ones(2, model.num_lobes, model.hidden_size)
    _, equal_weights, equal_entropy = model.route_lobes(equal_stack, summary, workspace, context)
    assert torch.allclose(equal_weights, torch.full_like(equal_weights, 1.0 / model.num_lobes), atol=1e-4)

    salient_stack = torch.ones(2, model.num_lobes, model.hidden_size)
    salient_stack[:, 2] *= 4.0
    _, salient_weights, salient_entropy = model.route_lobes(salient_stack, summary, workspace, context)
    assert torch.all(salient_weights.argmax(dim=-1) == 2)
    assert float(salient_weights[..., 2].mean()) > 0.90
    assert float(salient_entropy.mean()) < float(equal_entropy.mean())
