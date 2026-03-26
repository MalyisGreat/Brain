# CGWP Neuron

This sandbox holds a separate prototype of the Context-Gated Windowed Plateau Neuron.

Mechanisms kept explicit in code:

- sparse branch masks over basal inputs
- non-monotonic branch window event
- multiplicative context gate
- branch-local plateau trace with reset
- somatic readout over branch plateaus

Notes:

- branch masks are explicit fixed binary masks; the locked shared benchmark uses a dedicated 6-branch mask over the 4 benchmark channels
- branch gains remain continuous trainable relaxations, and the benchmark reports mask/effective sparsity proxies
- the shared benchmark under `../shared_benchmark/` is treated as immutable; this sandbox only reads its manifest and fixed train/val/test splits
- `--variant base` keeps the plain CGWP cell
- `--variant delay_coincidence` adds a structural branch-local delayed-coincidence path on top of the same windowed event and plateau update
- `--variant phase_locked_delay` further phase-modulates the masked branch drive before the same window/coincidence/plateau stack, which is the strongest locked-shared smoke variant so far

Files:

- `cgwp_model.py`: dataset generator and `CGWPNeuron`
- `cgwp_benchmark.py`: tiny train/eval CLI that writes per-seed metrics and `summary.json`
- `tests/test_cgwp_benchmark.py`: smoke tests for dataset, forward pass, and CLI execution

Quick smoke run:

```bash
python workspace/20260323_resonant_moonshot/cgwp_neuron/cgwp_benchmark.py --models cgwp --dataset locked_shared --variant base --seeds 0 --epochs 2 --batch-size 32 --device cpu --shared-benchmark-dir workspace/20260323_resonant_moonshot/shared_benchmark --output-dir workspace/20260323_resonant_moonshot/cgwp_neuron/shared_smoke_base
```
