# Moonshot Round 6

## Goal

Test a new family of ideas built around deeper memory quality:

- dual-timescale persistent traces
- corrective memory updates
- uncertainty-driven skipped-chunk rehearsal
- consensus chunk memory
- a combined persistent + corrective variant

## Variants Tested

- `moonshot_skipsemantic_persistent`
- `moonshot_skipsemantic_corrective`
- `moonshot_skipsemantic_uncertainty`
- `moonshot_skipsemantic_consensus`
- `moonshot_skipsemantic_persistent_corrective`

## Quick Screen

Source: `moonshot_round6_quick/summary.json`

- `moonshot_skipsemantic_persistent_corrective` was the only meaningful LM challenger.
- `consensus` and `corrective` were almost tied but weaker.
- `persistent` and `uncertainty` did not produce real gains.

## Verification Result

Source: `moonshot_round6_verify/summary.json`

- `moonshot_relboost_skipsemantic`
  - best val loss: `3.148431598002372`
  - token accuracy: `0.18622110322728314`
  - runtime: `61.790138300013496s`
- `moonshot_skipsemantic_persistent_corrective`
  - best val loss: `3.146209845135812`
  - token accuracy: `0.1859006637674525`
  - runtime: `63.82078089998686s`

The challenger gained only about `0.07%` on loss, was about `1.35%` slower, and slightly lost token accuracy.

## Native Probes

Source: `moonshot_round6_native.json`

- `async_bind`
  - `moonshot_relboost_skipsemantic`: `0.6903479297955831`
  - `moonshot_skipsemantic_persistent_corrective`: `0.6902312636375427`
- `role_completion`
  - `moonshot_relboost_skipsemantic`: `0.7055214047431946`
  - `moonshot_skipsemantic_persistent_corrective`: `0.7058871785799662`

So the native picture is effectively flat with a tiny async gain and a tiny role regression.

## Decision

No promotion.

Reason:

- the loss gain is too small to trust as a real step
- runtime got worse
- token accuracy got slightly worse
- native behavior is flat to slightly worse overall

## Takeaway

This family is interesting but not strong enough yet. The architecture still seems to benefit more from lightweight semantic rehearsal than from adding a deeper persistent memory hierarchy on top of the current chunked path.
