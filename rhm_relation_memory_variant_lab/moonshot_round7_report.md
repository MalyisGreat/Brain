# Moonshot Round 7

## Goal

Probe whether the current `moonshot_relboost_skipsemantic` winner can be improved by adding a deeper skipped-chunk control stack:

- dual-timescale persistent rehearsal traces
- corrective memory updates
- uncertainty-weighted skip traces
- consensus chunk memory
- a combined persistent + corrective path

## Variants

- `moonshot_skipsemantic_persistent`
- `moonshot_skipsemantic_corrective`
- `moonshot_skipsemantic_uncertainty`
- `moonshot_skipsemantic_consensus`
- `moonshot_skipsemantic_persistent_corrective`

## Quick Screen

Artifacts:

- `moonshot_round7_quick/summary.json`

Best quick challenger:

- `moonshot_skipsemantic_persistent_corrective`

Quick comparison vs current winner `moonshot_relboost_skipsemantic`:

- validation loss improved from `3.2652733793` to `3.2625238080`
- token accuracy improved from `0.1635461967` to `0.1647821775`
- runtime worsened from `60.51s` to `61.23s`

Interpretation:

- the combined persistent + corrective path was the only meaningful challenger
- all other new variants were effectively tied or worse
- the quick improvement margin was too small to trust without rerun

## Verification

Artifacts:

- `moonshot_round7_verify/summary.json`

Head-to-head rerun:

- `moonshot_relboost_skipsemantic`
  - loss `3.1484315980`
  - token accuracy `0.1862211032`
  - runtime `62.97s`
- `moonshot_skipsemantic_persistent_corrective`
  - loss `3.1462098451`
  - token accuracy `0.1859006638`
  - runtime `63.82s`

Interpretation:

- loss improved by only about `0.07%`
- runtime got worse by about `1.35%`
- token accuracy regressed slightly

This is not a strong enough win to replace the current champion.

## Native Probes

Artifacts:

- `moonshot_round7_native.json`

Results:

- `async_bind`
  - winner: `moonshot_skipsemantic_persistent_corrective` by a tiny margin
- `role_completion`
  - winner: `moonshot_relboost_skipsemantic` by a tiny margin

Interpretation:

- native-task movement was effectively flat
- the deeper persistent/corrective stack did not unlock a new behavior regime

## Decision

No promotion.

Keep `moonshot_relboost_skipsemantic` pinned as the current best architecture.

## Takeaway

The architecture still benefits more from lightweight semantic rehearsal on skipped chunks than from adding a deeper persistent hierarchy or explicit corrective memory terms. The next promising direction should focus on making memory contents more useful, not on stacking more rehearsal control.
