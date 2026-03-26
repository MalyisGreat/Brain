# Resonant Neuron Moonshot

This sandbox explores a brain-inspired alternative to point neurons for sequence learning.

Core idea:

- keep frequency-selective resonant subunits instead of only scalar activations
- let dendritic branches update local plateau memories sparsely
- use phase alignment and surprise events to control when memory is written
- let the soma combine branch summaries rather than forcing every token through dense all-to-all mixing

Files:

- `resonant_moonshot.py`: dataset, baseline models, novel phase-gated dendritic resonator, and experiment runner
- `test_resonant_moonshot.py`: smoke tests for dataset generation, model forward passes, and the CLI
- `results/summary.json`: aggregated metrics after running experiments

Suggested run:

```bash
python resonant_moonshot.py --models gru oscillator pgdr --seeds 0 1 --output-dir results
```
