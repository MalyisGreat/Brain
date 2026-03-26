from __future__ import annotations

import importlib.util
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.suite_tasks import SuiteTaskSpec


def _load_module_if_exists(module_name: str, relative_path: str):
    module_path = PROJECT_ROOT / relative_path
    if not module_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        return None
    return module


def _load_attr_if_exists(module_name: str, relative_path: str, attr_name: str):
    module = _load_module_if_exists(module_name, relative_path)
    if module is None:
        return None
    return getattr(module, attr_name, None)


def _load_primary_model_if_exists(folder_name: str, candidate_files: tuple[str, ...], candidate_attrs: tuple[str, ...]):
    for file_name in candidate_files:
        module = _load_module_if_exists(f"{folder_name}_{Path(file_name).stem}_loader", f"{folder_name}/{file_name}")
        if module is None:
            continue
        for attr_name in candidate_attrs:
            value = getattr(module, attr_name, None)
            if inspect.isclass(value) and issubclass(value, nn.Module):
                return value
        for value in module.__dict__.values():
            if inspect.isclass(value) and issubclass(value, nn.Module):
                init = inspect.signature(value.__init__)
                if "input_size" in init.parameters and "context_size" in init.parameters:
                    return value
    return None


PACDRClassifier = _load_attr_if_exists("pacdr_suite_loader", "pacdr_benchmark.py", "PACDRClassifier")
CGWPNeuron = _load_attr_if_exists("cgwp_suite_loader", "cgwp_neuron/cgwp_model.py", "CGWPNeuron")
PRDBNClassifier = _load_attr_if_exists("prdbn_suite_loader", "prdbn_neuron/prdbn_model.py", "PRDBNClassifier")
HybridRDNSequenceModel = _load_attr_if_exists(
    "hybrid_suite_loader",
    "hybrid_rdn_neuron/hybrid_rdn_model.py",
    "HybridRDNSequenceModel",
)
PolarisSequenceModel = _load_primary_model_if_exists(
    "polaris_crpn",
    ("polaris_model.py", "polaris_crpn_model.py"),
    ("PolarisCrpnSequenceModel", "PolarisSequenceModel"),
)
MosaicPacerSequenceModel = _load_primary_model_if_exists(
    "mosaic_pacer",
    ("mosaic_pacer_model.py", "mosaic_model.py"),
    ("MosaicPacerSequenceModel", "MosaicSequenceModel"),
)
ResonantHypergraphMemoryModel = _load_primary_model_if_exists(
    "rhm_relation_memory",
    ("rhm_model.py", "rhm_memory_model.py"),
    ("RhmMemorySequenceModel", "ResonantHypergraphMemoryModel", "ResonantHypergraphSequenceModel"),
)


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    build_model: Callable[[], nn.Module]
    regularizer_scale: float = 0.0
    regularizer_key: str = "event_rate"


class _SequenceProjector(nn.Module):
    def __init__(self, input_dim: int, context_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim + context_dim),
            nn.Linear(input_dim + context_dim, max(16, output_dim * 2)),
            nn.Tanh(),
            nn.Linear(max(16, output_dim * 2), output_dim),
        )

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        ctx = context.unsqueeze(1).expand(-1, x.shape[1], -1)
        return self.net(torch.cat([x, ctx], dim=-1))


class GenericGRUBaseline(nn.Module):
    def __init__(self, input_size: int, context_size: int, hidden_size: int = 40) -> None:
        super().__init__()
        self.context_proj = nn.Linear(context_size, input_size)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))

    def forward(self, x: Tensor, context: Tensor):
        projected_context = self.context_proj(context).unsqueeze(1)
        sequence, _ = self.gru(x + projected_context)
        return {"logits": self.head(sequence[:, -1]).squeeze(-1)}


class PACDRSuiteAdapter(nn.Module):
    def __init__(self, task_spec: SuiteTaskSpec) -> None:
        super().__init__()
        if PACDRClassifier is None:
            raise ImportError("PACDRClassifier is unavailable.")
        self.projector = _SequenceProjector(task_spec.input_dim, task_spec.context_dim, 4)
        self.core = PACDRClassifier()

    def forward(self, x: Tensor, context: Tensor):
        return self.core(self.projector(x, context))


class PRDBNSuiteAdapter(nn.Module):
    def __init__(self, task_spec: SuiteTaskSpec) -> None:
        super().__init__()
        if PRDBNClassifier is None:
            raise ImportError("PRDBNClassifier is unavailable.")
        self.projector = _SequenceProjector(task_spec.input_dim, task_spec.context_dim, 4)
        self.core = PRDBNClassifier()

    def forward(self, x: Tensor, context: Tensor):
        return self.core(self.projector(x, context))


class CGWPSuiteAdapter(nn.Module):
    def __init__(self, task_spec: SuiteTaskSpec) -> None:
        super().__init__()
        if CGWPNeuron is None:
            raise ImportError("CGWPNeuron is unavailable.")
        self.input_projector = _SequenceProjector(task_spec.input_dim, task_spec.context_dim, 6)
        self.context_projector = nn.Sequential(
            nn.LayerNorm(task_spec.context_dim),
            nn.Linear(task_spec.context_dim, 6),
            nn.Tanh(),
            nn.Linear(6, 2),
        )
        self.core = CGWPNeuron(input_dim=6, context_dim=2, delay_steps=(1, 3), phase_modulation=True)

    def forward(self, x: Tensor, context: Tensor):
        return self.core(self.input_projector(x, context), self.context_projector(context))


class HybridRDNSuiteAdapter(nn.Module):
    def __init__(self, task_spec: SuiteTaskSpec) -> None:
        super().__init__()
        if HybridRDNSequenceModel is None:
            raise ImportError("HybridRDNSequenceModel is unavailable.")
        self.core = HybridRDNSequenceModel(
            input_size=task_spec.input_dim,
            hidden_size=24,
            output_size=1,
            branches=4,
            phase_gate=True,
            goldilocks=True,
            apical_size=task_spec.context_dim,
        )
        self.head = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 1))

    def forward(self, x: Tensor, context: Tensor):
        apical = context.unsqueeze(1).expand(-1, x.shape[1], -1)
        output = self.core(x, apical=apical)
        sequence_logits = output["predictions"].squeeze(-1)
        pooled = torch.stack(
            [
                sequence_logits.mean(dim=-1),
                sequence_logits.max(dim=-1).values,
                sequence_logits[:, -1],
            ],
            dim=-1,
        )
        return {
            "logits": self.head(pooled).squeeze(-1),
            "event_rate": output.get("event_rate"),
            "active_fraction": output.get("active_fraction"),
        }


def _instantiate_common_model(model_cls: type[nn.Module], task_spec: SuiteTaskSpec, *, hidden_size: int = 32) -> nn.Module:
    signature = inspect.signature(model_cls)
    kwargs = {}
    for candidate in ("input_size", "input_dim"):
        if candidate in signature.parameters:
            kwargs[candidate] = task_spec.input_dim
    for candidate in ("context_size", "context_dim"):
        if candidate in signature.parameters:
            kwargs[candidate] = task_spec.context_dim
    for candidate in ("hidden_size", "hidden_dim", "state_size"):
        if candidate in signature.parameters:
            kwargs[candidate] = hidden_size
            break
    return model_cls(**kwargs)


def _make_optional_builder(model_cls: type[nn.Module] | None, hidden_size: int = 32) -> Callable[[SuiteTaskSpec], nn.Module]:
    def builder(task_spec: SuiteTaskSpec) -> nn.Module:
        if model_cls is None:
            raise ImportError("Requested architecture is not available on disk yet.")
        return _instantiate_common_model(model_cls, task_spec, hidden_size=hidden_size)

    return builder


def get_architecture_specs(task_spec: SuiteTaskSpec) -> dict[str, ArchitectureSpec]:
    polaris_builder = _make_optional_builder(PolarisSequenceModel, hidden_size=36)
    mosaic_builder = _make_optional_builder(MosaicPacerSequenceModel, hidden_size=36)
    rhm_builder = _make_optional_builder(ResonantHypergraphMemoryModel, hidden_size=48)
    specs = {
        "gru": ArchitectureSpec(
            name="gru",
            build_model=lambda: GenericGRUBaseline(task_spec.input_dim, task_spec.context_dim),
            regularizer_scale=0.0,
            regularizer_key="event_rate",
        ),
        "pacdr": ArchitectureSpec(
            name="pacdr",
            build_model=lambda: PACDRSuiteAdapter(task_spec),
            regularizer_scale=0.002,
            regularizer_key="event_rate",
        ),
        "cgwp": ArchitectureSpec(
            name="cgwp",
            build_model=lambda: CGWPSuiteAdapter(task_spec),
            regularizer_scale=0.001,
            regularizer_key="active_fraction",
        ),
        "prdbn": ArchitectureSpec(
            name="prdbn",
            build_model=lambda: PRDBNSuiteAdapter(task_spec),
            regularizer_scale=0.0,
            regularizer_key="event_rate",
        ),
        "hybrid_rdn": ArchitectureSpec(
            name="hybrid_rdn",
            build_model=lambda: HybridRDNSuiteAdapter(task_spec),
            regularizer_scale=0.001,
            regularizer_key="event_rate",
        ),
        "polaris": ArchitectureSpec(
            name="polaris",
            build_model=lambda: polaris_builder(task_spec),
            regularizer_scale=0.001,
            regularizer_key="event_rate",
        ),
        "mosaic_pacer": ArchitectureSpec(
            name="mosaic_pacer",
            build_model=lambda: mosaic_builder(task_spec),
            regularizer_scale=0.001,
            regularizer_key="event_rate",
        ),
        "rhm": ArchitectureSpec(
            name="rhm",
            build_model=lambda: rhm_builder(task_spec),
            regularizer_scale=0.0,
            regularizer_key="active_fraction",
        ),
    }
    specs["polaris_crpn"] = specs["polaris"]
    specs["rhm_memory"] = specs["rhm"]
    return specs


def build_architecture(name: str, task_spec: SuiteTaskSpec) -> ArchitectureSpec:
    specs = get_architecture_specs(task_spec)
    if name not in specs:
        raise KeyError(f"Unsupported suite architecture: {name}")
    return specs[name]
