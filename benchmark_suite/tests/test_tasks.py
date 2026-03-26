from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.tasks import SUITE_TASKS, ensure_suite_materialized, get_task_root


def test_suite_materialization(tmp_path: Path) -> None:
    roots = ensure_suite_materialized(tmp_path)
    assert set(roots.keys()) == set(SUITE_TASKS.keys())

    for task_name, spec in SUITE_TASKS.items():
        task_root = get_task_root(task_name, tmp_path)
        manifest_path = task_root / "manifest.json"
        assert manifest_path.exists()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["spec"]["name"] == spec.name
        for split_name, expected_size in (
            ("train", spec.train_size),
            ("val", spec.val_size),
            ("test", spec.test_size),
        ):
            split_path = task_root / "splits" / f"{split_name}.pt"
            assert split_path.exists()
            payload = torch.load(split_path, map_location="cpu")
            assert payload["x"].shape == (expected_size, spec.seq_len, spec.input_dim)
            assert payload["context"].shape == (expected_size, spec.context_dim)
            assert payload["y"].shape == (expected_size,)
