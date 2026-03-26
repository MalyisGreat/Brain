from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

try:
    from .locked_context_phase_benchmark import DEFAULT_SPEC
except ImportError:
    from locked_context_phase_benchmark import DEFAULT_SPEC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_attr(module_name: str, relative_path: str, attr_name: str):
    module_path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, attr_name)


CGWPNeuron = _load_attr("cgwp_model_shared_loader", "cgwp_neuron/cgwp_model.py", "CGWPNeuron")
HybridRDNSequenceModel = _load_attr(
    "hybrid_rdn_model_shared_loader",
    "hybrid_rdn_neuron/hybrid_rdn_model.py",
    "HybridRDNSequenceModel",
)
PACDRClassifier = _load_attr("pacdr_benchmark_shared_loader", "pacdr_benchmark.py", "PACDRClassifier")
PRDBNClassifier = _load_attr("prdbn_model_shared_loader", "prdbn_neuron/prdbn_model.py", "PRDBNClassifier")


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    build_model: Callable[[], nn.Module]
    regularizer_scale: float = 0.0
    regularizer_key: str = "event_rate"


def _phase_signed_cos(x: Tensor, context: Tensor) -> Tensor:
    preferred_sign = torch.where(context[:, 2:3] > 0.5, -1.0, 1.0)
    return x[:, :, 3] * preferred_sign


def _target_and_distractor_pulses(x: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
    target_a = context[:, 0:1]
    target_b = context[:, 1:2]
    target = (x[:, :, 0] * target_a) + (x[:, :, 1] * target_b)
    distractor = (x[:, :, 1] * target_a) + (x[:, :, 0] * target_b)
    return target, distractor


class PACDRLockedAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = PACDRClassifier()

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        target, distractor = _target_and_distractor_pulses(x, context)
        remapped = torch.stack(
            [
                target,
                x[:, :, 2],
                _phase_signed_cos(x, context),
                distractor,
            ],
            dim=-1,
        )
        return self.core(remapped)


class PRDBNLockedAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = PRDBNClassifier()

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        target, distractor = _target_and_distractor_pulses(x, context)
        remapped = torch.stack(
            [
                target,
                x[:, :, 2],
                _phase_signed_cos(x, context),
                distractor,
            ],
            dim=-1,
        )
        return self.core(remapped)


class HybridRDNLockedAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = HybridRDNSequenceModel(
            input_size=DEFAULT_SPEC.input_dim,
            hidden_size=20,
            output_size=1,
            branches=3,
            phase_gate=True,
            goldilocks=True,
            apical_size=DEFAULT_SPEC.context_dim,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, 1),
        )

    def forward(self, x: Tensor, context: Tensor) -> dict[str, Tensor]:
        apical = context.unsqueeze(1).expand(-1, x.shape[1], -1)
        out = self.core(x, apical=apical)
        seq_logits = out["predictions"].squeeze(-1)
        pooled = torch.stack(
            [
                seq_logits.mean(dim=-1),
                seq_logits.max(dim=-1).values,
                seq_logits[:, -1],
            ],
            dim=-1,
        )
        logits = self.head(pooled).squeeze(-1)
        return {
            "logits": logits,
            "event_rate": out["event_rate"],
            "active_fraction": out["active_fraction"],
        }


def get_architecture_specs() -> dict[str, ArchitectureSpec]:
    return {
        "pacdr": ArchitectureSpec(
            name="pacdr",
            build_model=PACDRLockedAdapter,
            regularizer_scale=0.003,
            regularizer_key="event_rate",
        ),
        "cgwp": ArchitectureSpec(
            name="cgwp",
            build_model=lambda: CGWPNeuron(input_dim=DEFAULT_SPEC.input_dim, context_dim=DEFAULT_SPEC.context_dim),
            regularizer_scale=0.001,
            regularizer_key="active_fraction",
        ),
        "prdbn": ArchitectureSpec(
            name="prdbn",
            build_model=PRDBNLockedAdapter,
            regularizer_scale=0.0,
            regularizer_key="event_rate",
        ),
        "hybrid_rdn": ArchitectureSpec(
            name="hybrid_rdn",
            build_model=HybridRDNLockedAdapter,
            regularizer_scale=0.001,
            regularizer_key="event_rate",
        ),
    }


def build_architecture(name: str) -> ArchitectureSpec:
    specs = get_architecture_specs()
    if name not in specs:
        raise KeyError(f"Unsupported locked-benchmark architecture: {name}")
    return specs[name]
