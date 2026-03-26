# Shared Locked Benchmark

This folder holds the common benchmark contract for the moonshot neuron sandboxes.

Current shared task:

- `locked_context_phase_window_v1`

What it tests:

- interval sensitivity
- slow-phase gating
- context-dependent routing
- Goldilocks amplitude sensitivity
- distractor robustness

Leakage policy:

- train, validation, and test splits are materialized separately
- split seeds are fixed in the manifest
- architecture lanes should train only on `train.pt`
- improvements should be judged against the same held-out `val.pt` and `test.pt`

Files:

- `locked_context_phase_benchmark.py`: deterministic split generator and loader
- `harness.py`: leakage-safe loader, checksum verifier, and shared binary train/eval runner
- `architecture_adapters.py`: benchmark-side model registry and context/input adapters for PACDR, CGWP, PRDBN, and Hybrid RDN
- `run_locked_architectures.py`: unified CLI to run the registered architectures through the same locked task
- `smoke_baseline.py`: tiny end-to-end smoke runner against the locked splits
- `manifest.json`: split metadata and checksums
- `splits/train.pt`, `splits/val.pt`, `splits/test.pt`: locked benchmark artifacts after preparation

Reusable harness contract:

- verify the manifest and split checksums before loading data
- train only on `train.pt`
- select checkpoints on `val.pt`
- report final metrics on `test.pt`
- carry manifest and split hashes into the run summary so comparisons stay tied to the same locked benchmark

Minimal usage from another lane:

```python
from pathlib import Path

from shared_benchmark.harness import BenchmarkRunConfig, run_binary_benchmark

summary = run_binary_benchmark(
    model,
    config=BenchmarkRunConfig(
        benchmark_root=Path("e:/DEVNEW/workspace/20260323_resonant_moonshot/shared_benchmark"),
        output_dir=Path("e:/DEVNEW/workspace/20260323_resonant_moonshot/my_architecture/locked_runs"),
        epochs=3,
        train_batch_size=32,
        eval_batch_size=64,
        device="cpu",
    ),
)
```

Unified architecture comparison command:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark\run_locked_architectures.py --models pacdr cgwp prdbn hybrid_rdn --seeds 0 --epochs 1 --max-train-batches 1 --max-eval-batches 1 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark\unified_smoke
```

Expected model contract:

- default forward signature: `model(x, context)`
- return either a logits tensor shaped like `[batch]` / `[batch, 1]`, or a dict with `logits`
- optional scalar aux metrics in the output dict:
  - `event_rate`
  - `active_fraction`
  - `mask_sparsity`
  - `effective_weight_sparsity`

Fast smoke command:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark\smoke_baseline.py --epochs 1 --max-train-batches 1 --max-eval-batches 1
```

Unified runner output contract:

- per-model run JSON files in `OUTPUT_DIR/<model>/<model>_seed<seed>.json`
- aggregate machine-readable summary in `OUTPUT_DIR/summary.json`
- flat comparison table in `OUTPUT_DIR/summary.csv`

The unified summary rows carry:

- `model`
- `seed`
- `params`
- `best_epoch`
- `val_loss`
- `val_accuracy`
- `test_loss`
- `test_accuracy`
- optional sparsity/event metrics when the model exposes them
- `runtime_sec`
- `manifest_sha256`

Leakage-safe conventions:

- `manifest.json` and `splits/*.pt` are treated as immutable benchmark artifacts
- every benchmark invocation verifies split checksums before reading data
- training uses only `train.pt`; selection uses only `val.pt`; final reporting uses only `test.pt`
