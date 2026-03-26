from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import BenchmarkRunConfig, run_binary_benchmark, verify_locked_artifacts
from architecture_adapters import get_architecture_specs
from smoke_baseline import TinyLockedBaseline


def test_locked_artifacts_verify_against_manifest() -> None:
    verified = verify_locked_artifacts(ROOT)

    assert verified["benchmark_name"] == "locked_context_phase_window_v1"
    assert set(verified["splits"]) == {"train", "val", "test"}
    assert verified["splits"]["train"]["size"] == 512
    assert len(verified["manifest_sha256"]) == 64


def test_run_binary_benchmark_smoke(tmp_path: Path) -> None:
    summary = run_binary_benchmark(
        TinyLockedBaseline(),
        config=BenchmarkRunConfig(
            benchmark_root=ROOT,
            output_dir=tmp_path,
            epochs=1,
            train_batch_size=16,
            eval_batch_size=16,
            max_train_batches=1,
            max_eval_batches=1,
        ),
    )

    payload = asdict(summary)
    assert payload["benchmark_name"] == "locked_context_phase_window_v1"
    assert 0.0 <= payload["val_accuracy"] <= 1.0
    assert 0.0 <= payload["test_accuracy"] <= 1.0
    assert (tmp_path / "locked_context_phase_seed0.json").exists()


def test_architecture_registry_lists_all_locked_models() -> None:
    specs = get_architecture_specs()
    assert set(specs) == {"pacdr", "cgwp", "prdbn", "hybrid_rdn"}
