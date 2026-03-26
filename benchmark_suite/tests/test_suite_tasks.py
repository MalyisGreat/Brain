from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from benchmark_suite.suite_adapters import build_suite_architecture
from benchmark_suite.suite_tasks import get_task_specs, materialize_suite
from shared_benchmark.harness import verify_locked_artifacts


def test_prepare_suite_materializes_manifests(tmp_path: Path) -> None:
    manifest = materialize_suite(tmp_path)
    for task_entry in manifest["tasks"]:
        task_root = Path(task_entry["task_root"])
        verified = verify_locked_artifacts(task_root)
        assert verified["benchmark_name"] == task_entry["task"]


def test_existing_suite_models_build_and_forward() -> None:
    spec = get_task_specs()["local_motif_control_v1"]
    batch_x = torch.randn(3, spec.seq_len, spec.input_dim)
    batch_context = torch.randn(3, spec.context_dim)
    for model_name in ("gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"):
        model_spec = build_suite_architecture(model_name, spec)
        model = model_spec.build_model()
        out = model(batch_x, batch_context)
        assert isinstance(out, (dict, torch.Tensor))
