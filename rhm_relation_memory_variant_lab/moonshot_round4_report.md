# Moonshot Round 4

## Goal

Probe three new mechanism families on top of `moonshot_retnet_relboost`:

- contrastive foil reads
- proto-write chunk accumulation
- explicit write-budget control

The target was a real overall improvement, not just another variant that wins on one metric and loses elsewhere.

## Variants Tested

- `moonshot_relboost_contrastive`
- `moonshot_relboost_proto`
- `moonshot_relboost_budget`
- `moonshot_relboost_contrastive_proto`
- `moonshot_relboost_condbudget`

## Quick Screen

Source: `moonshot_round4_quick/summary.json`

- `moonshot_relboost_budget` was the only variant with any real LM-loss gain.
- `moonshot_relboost_condbudget` was the only real efficiency play.
- `contrastive`, `proto`, and `contrastive_proto` were effectively flat or worse.

## Verification Result

Source: `moonshot_round4_verify/summary.json`

- `moonshot_retnet_relboost`
  - best val loss: `3.1546783746202904`
  - token accuracy: `0.18368810559243154`
  - runtime: `66.67908969998825s`
- `moonshot_relboost_budget`
  - best val loss: `3.1512200399077055`
  - token accuracy: `0.185473411154345`
  - runtime: `67.18289890000597s`
- `moonshot_relboost_condbudget`
  - best val loss: `3.2009977706866395`
  - token accuracy: `0.15973144121461813`
  - runtime: `56.94809970000642s`

## Native Probes

Source: `moonshot_round4_native.json`

- `moonshot_relboost_budget`
  - slightly worse `async_bind` than `moonshot_retnet_relboost`
  - slightly worse `role_completion` than `moonshot_retnet_relboost`
- `moonshot_relboost_condbudget`
  - clearly worse on both native probes, even though it is faster

## Decision

No promotion.

Reason:

- `moonshot_relboost_budget` improved LM loss only slightly, but it was slower and slightly worse on the native probes.
- `moonshot_relboost_condbudget` is a valid efficiency challenger, but it is not a better architecture overall.

## Takeaway

The architecture still responds to better write selectivity, but the gains from write-budgeting are too small and too narrow to replace `moonshot_retnet_relboost`. The next promising direction is likely a stronger memory-utility signal rather than more gating on writes.
