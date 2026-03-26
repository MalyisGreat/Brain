# PRDBN Sandbox

Separate prototype area for the Phase-Resonant Dendritic Burst Neuron.

Mechanisms kept explicit:

- multiple resonant basal branches
- separate apical pathway
- phase coherence across branches
- burst gate and tonic state as separate quantities
- simple learned branch delays and phase offsets

Files:

- `prdbn_model.py`: dataset generator, PRDBN cell, and classifier
- `prdbn_benchmark.py`: tiny benchmark runner that writes per-seed JSON plus `summary.json`
- `tests/test_prdbn_benchmark.py`: smoke tests for data generation, forward pass, and CLI execution

Suggested smoke run:

```bash
python prdbn_benchmark.py --models prdbn --seeds 0 --train-size 128 --val-size 64 --test-size 64 --seq-len 64 --epochs 2 --batch-size 32 --device cpu --output-dir smoke_out
```

Locked shared benchmark smoke run:

```bash
python prdbn_benchmark.py --models prdbn --dataset locked_shared --seeds 0 --epochs 1 --batch-size 16 --device cpu --shared-benchmark-dir ../shared_benchmark --shared-train-limit 32 --shared-val-limit 16 --shared-test-limit 16 --output-dir locked_shared_smoke
```
