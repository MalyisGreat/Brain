from __future__ import annotations

from torch import nn

from .rhm_model import ResonantHypergraphMemoryModel


def build_suite_model(task_name: str, input_dim: int, context_dim: int) -> nn.Module:
    """
    Build the import-safe model instance expected by the shared benchmark suite.

    Unknown task names fall back to the same stable small synthesis preset.
    """
    presets = {
        "locked_context_phase": {"hidden_size": 40, "num_cells": 12, "num_bands": 3, "variant": "synthesis"},
        "locked_context_phase_window_v1": {
            "hidden_size": 40,
            "num_cells": 12,
            "num_bands": 3,
            "variant": "synthesis",
        },
        "completion": {"hidden_size": 48, "num_cells": 16, "num_bands": 3, "variant": "synthesis"},
    }
    config = presets.get(task_name, presets["locked_context_phase_window_v1"])
    return ResonantHypergraphMemoryModel(
        input_size=input_dim,
        context_size=context_dim,
        hidden_size=config["hidden_size"],
        num_cells=config["num_cells"],
        num_bands=config["num_bands"],
        variant=config["variant"],
    )
