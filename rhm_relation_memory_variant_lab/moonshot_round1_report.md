# Moonshot Round 1

Goal: search for more novel RHM mutations on top of the compute-base champion and keep only changes that help.

Base champion entering this round:

- `compute_celllite_condskip`

Moonshot variants tested:

- `moonshot_celllite_confgate`
- `moonshot_celllite_delta`
- `moonshot_celllite_transport`
- `moonshot_celllite_refine`
- `moonshot_combo_conftransport`

Quick round (`moonshot_round1_quick/summary.json`):

- `moonshot_celllite_refine`: `3.3776`, `74.51s`
- `moonshot_celllite_delta`: `3.3778`, `61.26s`
- `compute_celllite_condskip`: `3.3802`, `60.67s`
- `moonshot_celllite_confgate`: `3.3814`, `61.63s`
- `moonshot_celllite_transport`: `3.3850`, `68.62s`
- `moonshot_combo_conftransport`: `3.5329`, `72.06s`

Finalists:

- `compute_celllite_condskip`
- `moonshot_celllite_delta`
- `moonshot_celllite_refine`

Verification (`moonshot_round1_verify/summary.json`):

- `moonshot_celllite_refine`: `3.2056`, `77.02s`
- `moonshot_celllite_delta`: `3.2071`, `63.72s`
- `compute_celllite_condskip`: `3.2072`, `65.06s`

Native checks (`moonshot_round1_native.json`):

- all three finalists were very similar
- `moonshot_celllite_refine` had the best async-bind loss of the three
- none materially fixed the existing role-completion regression

Decision:

- promote `moonshot_celllite_delta` as the new compute-base champion

Why:

- essentially tied for best verification loss
- faster than `compute_celllite_condskip`
- much cheaper than `moonshot_celllite_refine`

Why not `moonshot_celllite_refine`:

- best loss, but too slow for the compute-base objective

Why not `moonshot_combo_conftransport`:

- the combined confidence/transport stack regressed badly and is not worth keeping
