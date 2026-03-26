# MOSAIC PACER Prototype

`mosaic_pacer` is a runnable PyTorch prototype for a MOSAIC-style sequence model built from PACER neurons.

Core design:

- PACER compartments: each lobe has proximal, lateral, apical, and modulatory resonant compartments.
- Explicit coherence gating: pairwise phase agreement across compartments is measured directly and gates lobe activity.
- Workspace/router stack: lobe outputs are routed into a small multi-slot workspace and read back into the sequence summary.
- Import-safe integration: the primary class is `MosaicPacerSequenceModel(input_size=..., context_size=...)` and the suite hook is `build_suite_model(task_name, input_dim, context_dim)`.

Files:

- `mosaic_pacer_model.py`: import-safe primary model class.
- `suite_adapter.py`: benchmark-suite builder contract.
- `benchmark.py`: local runner for one task or the full moonshot suite.
- `tests/test_mosaic_pacer.py`: constructor, forward, adapter, and CLI smoke coverage.
- `smoke_out/`: tiny benchmark artifacts generated from a one-seed smoke run.

Run tests:

```powershell
python -m pytest e:\DEVNEW\workspace\20260323_resonant_moonshot\mosaic_pacer\tests -q
```

Run a single-task smoke benchmark:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\mosaic_pacer\benchmark.py --task phase_context --seeds 0 --epochs 1 --max-train-batches 2 --max-eval-batches 1 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\mosaic_pacer\smoke_out
```

Run the suite smoke:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\mosaic_pacer\benchmark.py --task suite --seeds 0 --epochs 1 --max-train-batches 1 --max-eval-batches 1 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\mosaic_pacer\smoke_out
```
