# Mechanism Report

## Overall

- `rhm`: 0.5906 mean test accuracy, 34485 params, 22.46s mean runtime
- `prdbn`: 0.5698 mean test accuracy, 501 params, 12.45s mean runtime
- `cgwp`: 0.5443 mean test accuracy, 475 params, 5.20s mean runtime
- `polaris`: 0.5349 mean test accuracy, 18426 params, 36.41s mean runtime
- `mosaic_pacer`: 0.5328 mean test accuracy, 41431 params, 119.11s mean runtime
- `pacdr`: 0.5292 mean test accuracy, 360 params, 11.08s mean runtime
- `hybrid_rdn`: 0.5141 mean test accuracy, 7033 params, 40.10s mean runtime
- `gru`: 0.4922 mean test accuracy, 6161 params, 2.24s mean runtime

## Per-Task Winners

- `async_multimodal_binding_v1`: `rhm`
- `interval_xor_binding_v1`: `rhm`
- `inverse_relation_completion_v1`: `cgwp`
- `phase_context_binding_v2`: `pacdr`
- `relational_role_completion_v1`: `gru`

## Control Probe

The revised control task remained low-signal under the current training budget, so it is reported separately and excluded from the mechanism ranking.

- `prdbn`: 0.5312
- `gru`: 0.5260
- `mosaic_pacer`: 0.5104
- `rhm`: 0.5104
- `cgwp`: 0.5000
- `hybrid_rdn`: 0.4896
- `polaris`: 0.4896
- `pacdr`: 0.4792