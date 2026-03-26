# Benchmark Suite

This folder holds the locked shared benchmark suite for the moonshot architectures.

The current battery is intentionally mixed:

- `local_motif_control_v1`
- `phase_context_binding_v2`
- `interval_xor_binding_v1`
- `async_multimodal_binding_v1`
- `inverse_relation_completion_v1`
- `relational_role_completion_v1`

Why this battery exists:

- `local_motif_control_v1` is an easy control, so broken models show up immediately.
- `phase_context_binding_v2` tests phase-sensitive temporal gating.
- `interval_xor_binding_v1` tests multi-timescale interval sensitivity.
- `async_multimodal_binding_v1` tests asynchronous binding with clutter.
- `inverse_relation_completion_v1` tests reverse-direction relational lookup.
- `relational_role_completion_v1` tests ternary role completion under distractors.

Preparation:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\benchmark_suite\prepare_suite.py --suite-root e:\DEVNEW\workspace\20260323_resonant_moonshot\benchmark_suite
```

Full suite runner:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\benchmark_suite\run_suite.py --epochs 3 --seeds 0 1 2 --device cpu
```

Analysis report:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\benchmark_suite\analyze_suite.py --summary e:\DEVNEW\workspace\20260323_resonant_moonshot\benchmark_suite\some_run\summary.json
```

Integration contract for architecture folders:

- expose one importable primary model class with forward signature `model(x, context)`
- the primary class should be constructible with at least `input_size` and `context_size` kwargs
- keep imports free of CLI side effects

Authoritative ranking signal:

- use `summary.json` plus `analysis.json`
- compare by locked multi-seed `mean_test_accuracy`
- use `mean_rank`, `task_wins`, and `delta_vs_gru_mean_test_accuracy` for context
- do not rank from one-batch smoke runs
