# Resonant Hypergraph Memory

`rhm_memory` is an isolated PyTorch prototype for Resonant Hypergraph Memory.

Primary import-safe model:

- `RhmMemorySequenceModel` in [rhm_memory_model.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\rhm_memory_model.py)
- core implementation remains in [rhm_model.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\rhm_model.py)

Mechanisms kept explicit:

- writable k-ary relation cells with role-conditioned slot keys
- working bands with decayed resonant state
- phase-ported write and read modulation
- masked-port completion over partial relation queries
- benchmark-safe `model(x, context)` forward with aux metrics

Files:

- `rhm_memory_model.py`: primary benchmark-facing model class
- `rhm_model.py`: primary model class
- `suite_adapter.py`: exposes `build_suite_model(task_name, input_dim, context_dim)`
- `synthetic_completion.py`: tiny synthetic relation-completion dataset
- `benchmark.py`: local completion benchmark plus locked-suite smoke entrypoint
- `tests/`: forward and CLI smoke tests

Quick completion smoke:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\benchmark.py --dataset completion --variants conservative synthesis --seeds 0 --epochs 1 --batch-size 16 --train-samples 96 --val-samples 32 --test-samples 32 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\smoke_out
```

Locked benchmark smoke:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\benchmark.py --dataset locked_suite --variants synthesis --seeds 0 --epochs 1 --batch-size 16 --max-train-batches 1 --max-eval-batches 1 --shared-benchmark-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_memory\suite_smoke
```

Notes:

- constructor compatibility is stable: `input_size`, `context_size`, and optional `hidden_size`, `num_cells`, `num_bands`, `arity`, `port_dim`, `variant`
- public import contract is stable through `RhmMemorySequenceModel`
- all writes stay inside `rhm_memory`; the locked shared benchmark is read-only input
