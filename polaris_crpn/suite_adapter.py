from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from .polaris_crpn_model import PolarisCrpnSequenceModel


@dataclass(frozen=True)
class _TaskConfig:
    hidden_size: int
    num_lobes: int
    branches_per_lobe: int


_DEFAULT_CONFIG = _TaskConfig(hidden_size=48, num_lobes=3, branches_per_lobe=4)
_TASK_CONFIGS: dict[str, _TaskConfig] = {
    "phase_context": _TaskConfig(hidden_size=40, num_lobes=3, branches_per_lobe=4),
    "phase_context_binding_v2": _TaskConfig(hidden_size=40, num_lobes=3, branches_per_lobe=4),
    "async_multimodal": _TaskConfig(hidden_size=48, num_lobes=4, branches_per_lobe=4),
    "async_multimodal_binding_v1": _TaskConfig(hidden_size=48, num_lobes=4, branches_per_lobe=4),
    "role_completion": _TaskConfig(hidden_size=56, num_lobes=4, branches_per_lobe=5),
    "inverse_relation_completion_v1": _TaskConfig(hidden_size=56, num_lobes=4, branches_per_lobe=5),
}


def build_suite_model(task_name: str, input_dim: int, context_dim: int) -> nn.Module:
    config = _TASK_CONFIGS.get(task_name, _DEFAULT_CONFIG)
    return PolarisCrpnSequenceModel(
        input_size=input_dim,
        context_size=context_dim,
        hidden_size=config.hidden_size,
        num_lobes=config.num_lobes,
        branches_per_lobe=config.branches_per_lobe,
    )


__all__ = ["build_suite_model"]
