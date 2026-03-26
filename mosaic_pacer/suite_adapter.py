from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from .mosaic_pacer_model import MosaicPacerSequenceModel


@dataclass(frozen=True)
class _TaskConfig:
    hidden_size: int
    num_lobes: int
    cells_per_lobe: int
    workspace_slots: int


_DEFAULT_CONFIG = _TaskConfig(hidden_size=48, num_lobes=3, cells_per_lobe=12, workspace_slots=2)
_TASK_CONFIGS: dict[str, _TaskConfig] = {
    "phase_context": _TaskConfig(hidden_size=40, num_lobes=3, cells_per_lobe=10, workspace_slots=2),
    "phase_context_binding_v2": _TaskConfig(hidden_size=40, num_lobes=3, cells_per_lobe=10, workspace_slots=2),
    "async_multimodal": _TaskConfig(hidden_size=48, num_lobes=4, cells_per_lobe=12, workspace_slots=2),
    "async_multimodal_binding_v1": _TaskConfig(hidden_size=48, num_lobes=4, cells_per_lobe=12, workspace_slots=2),
    "role_completion": _TaskConfig(hidden_size=56, num_lobes=4, cells_per_lobe=14, workspace_slots=3),
    "relational_role_completion_v1": _TaskConfig(hidden_size=56, num_lobes=4, cells_per_lobe=14, workspace_slots=3),
    "inverse_relation_completion_v1": _TaskConfig(hidden_size=56, num_lobes=4, cells_per_lobe=14, workspace_slots=3),
}


def build_suite_model(task_name: str, input_dim: int, context_dim: int) -> nn.Module:
    config = _TASK_CONFIGS.get(task_name, _DEFAULT_CONFIG)
    return MosaicPacerSequenceModel(
        input_size=input_dim,
        context_size=context_dim,
        hidden_size=config.hidden_size,
        num_lobes=config.num_lobes,
        cells_per_lobe=config.cells_per_lobe,
        workspace_slots=config.workspace_slots,
    )


__all__ = ["build_suite_model"]
