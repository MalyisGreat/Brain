# Hybrid RDN Sandbox

Separate prototype area for the Hybrid Resonant Dendritic Neuron.

Mechanisms kept explicit:

- multi-branch complex resonant state
- smooth analog resonant transport path
- selective coincidence path gated by phase alignment
- Goldilocks energy bump for mid-range branch activation
- hybrid branch output that combines analog and selective paths
- recurrent somatic integration with adaptation

Files:

- `hybrid_rdn_model.py`: datasets, Hybrid RDN cell, resonator ablation, and GRU baseline components
- `hybrid_rdn_benchmark.py`: tiny benchmark runner for `phase_language` or `multi_sine`
- `tests/test_hybrid_rdn_benchmark.py`: smoke tests for datasets, forward passes, and CLI execution

Suggested tiny run:

```bash
python e:\DEVNEW\workspace\20260323_resonant_moonshot\hybrid_rdn_neuron\hybrid_rdn_benchmark.py --task phase_language --models gru resonator hybrid_rdn --seeds 0 --train-size 128 --val-size 64 --test-size 64 --seq-len 48 --epochs 2 --batch-size 32 --device cpu --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\hybrid_rdn_neuron\smoke_out
```
