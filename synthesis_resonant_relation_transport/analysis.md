# Synthesis Lane Notes

## Current evidence

Direct byte-LM results at 60 updates came from
`fineweb_benchmark/causal_lm_full_v2_cuda_u60/analysis.md`:

- `gru`: `2.5781` test loss, fastest dense transport baseline.
- `rhm`: `2.6593` test loss, strongest moonshot.
- `polaris`: `2.7602` test loss and still improving.
- `hybrid_rdn`: `2.7687` test loss and still improving.
- `prdbn`, `pacdr`, `cgwp`: roughly `3.11` to `3.16`.
- `mosaic_pacer`: too slow for the gain.

The cross-benchmark note in
`fineweb_benchmark/causal_lm_full_v2_cuda_u60/extended_analysis.md`
already points at the useful split:

- `RHM` contributes the only memory core that transfers to direct LM.
- `Hybrid RDN` and `Polaris` contribute smooth analog transport and
  multi-timescale routing that keep improving with more updates.
- `PACDR` and `PRDBN` expose a calibration lesson rather than a full template:
  event gates need homeostatic control, because direct LM punishes both
  collapsed activity and saturated activity.

## Mechanisms worth keeping

From `rhm_relation_memory/rhm_model.py`:

- Soft writable cells with decayed key/value state.
- Read strength that biases recall toward still-relevant cells.
- Phase-conditioned writes instead of writing on every step.

From `hybrid_rdn_neuron/hybrid_rdn_model.py`:

- Continuous resonant transport with learned periods and damping.
- A soft Goldilocks window over branch energy.
- Dense soma path so sparse selectivity does not kill gradient flow.

From `polaris_crpn/polaris_model.py`:

- Multi-timescale bands with a learned router.
- Routing based on both learned preference and current salience.

From `pacdr_benchmark.py` and `prdbn_neuron/prdbn_model.py`:

- Homeostatic rate control is worth copying.
- Hard gates are not. The direct-LM failures were gate collapse and gate
  saturation, so the synthesis model uses a soft write-rate bias instead.

## New design

The model in this folder combines:

1. A GRU transport path for reliable token-to-token credit flow.
2. A resonant bank with Polaris-style soft routing across timescales.
3. An RHM-style writable memory bank with key/value cells and strength.
4. A PACDR-style homeostatic bias, but only on the write gate.

The implementation goal is not to reproduce the whole prior stack. It is to
keep the parts that had evidence on the current benchmarks while avoiding the
components that were either brittle or too expensive.
