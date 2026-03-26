from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polaris_model import CRPNLobe, PolarisSequenceModel, _build_lobe_masks


def test_build_lobe_masks_partition_and_global_lobe() -> None:
    masks = _build_lobe_masks(input_size=8, num_lobes=3)
    assert masks.shape == (3, 8)
    assert torch.equal(masks[0], torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    assert torch.equal(masks[1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))
    assert torch.equal(masks[2], torch.ones(8))


def test_crpn_lobe_mask_ablation_changes_drive() -> None:
    lobe = CRPNLobe(
        input_size=4,
        context_size=2,
        hidden_size=4,
        branches=2,
        mask=torch.tensor([1.0, 1.0, 0.0, 0.0]),
        base_period=6.0,
    )
    with torch.no_grad():
        lobe.input_proj.weight.fill_(1.0)
        lobe.input_proj.bias.zero_()
        lobe.hidden_proj.weight.zero_()
        lobe.hidden_proj.bias.zero_()
        lobe.apical_proj.weight.zero_()
        lobe.apical_proj.bias.zero_()
        lobe.carrier_context_proj.weight.zero_()
        lobe.carrier_summary_proj.weight.zero_()
        lobe.carrier_summary_proj.bias.zero_()
        lobe.readout.weight.fill_(1.0)
        lobe.readout.bias.zero_()
        lobe.predictive_proj.weight.zero_()
        lobe.predictive_proj.bias.zero_()
        lobe.output_signal_proj.weight.zero_()
        lobe.output_predictive_proj.weight.zero_()
        lobe.output_predictive_proj.bias.zero_()

    summary = torch.zeros(1, 4)
    context = torch.zeros(1, 2)
    state = lobe.init_state(batch_size=1, device=torch.device("cpu"))
    front_out, front_metrics, _ = lobe.forward_step(torch.tensor([[1.0, 1.0, 0.0, 0.0]]), context, summary, state)
    back_out, back_metrics, _ = lobe.forward_step(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), context, summary, state)

    assert float(front_out.abs().mean()) > (float(back_out.abs().mean()) + 0.10)
    assert float(front_metrics["active_fraction"]) > float(back_metrics["active_fraction"])


def test_route_lobes_calibrates_to_salient_lobe() -> None:
    torch.manual_seed(0)
    model = PolarisSequenceModel(input_size=6, context_size=2, hidden_size=8, num_lobes=3, branches_per_lobe=2)
    with torch.no_grad():
        for layer in model.router:
            if hasattr(layer, "weight"):
                layer.weight.zero_()
            if hasattr(layer, "bias"):
                layer.bias.zero_()
        model.router_gain.fill_(1.0)
        model.salience_gain.fill_(1.0)

    summary = torch.zeros(2, model.hidden_size)
    context = torch.zeros(2, model.context_size)
    equal_stack = torch.ones(2, model.num_lobes, model.hidden_size)
    _, equal_weights, equal_entropy = model.route_lobes(equal_stack, summary, context)
    assert torch.allclose(equal_weights, torch.full_like(equal_weights, 1.0 / model.num_lobes), atol=1e-4)
    assert torch.allclose(equal_entropy, torch.ones_like(equal_entropy), atol=1e-4)

    salient_stack = torch.ones(2, model.num_lobes, model.hidden_size)
    salient_stack[:, 1] *= 4.0
    _, salient_weights, salient_entropy = model.route_lobes(salient_stack, summary, context)
    assert torch.all(salient_weights.argmax(dim=-1) == 1)
    assert float(salient_weights[:, 1].mean()) > 0.90
    assert float(salient_entropy.mean()) < float(equal_entropy.mean())
