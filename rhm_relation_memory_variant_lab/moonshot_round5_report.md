# Moonshot Round 5

## Goal

Move past local gating tweaks and attack memory usefulness directly with new state:

- cell utility traces
- semantic trace memory
- semantic anti-interference
- skipped-chunk semantic rehearsal

## Variants Tested

- `moonshot_relboost_utility`
- `moonshot_relboost_semtrace`
- `moonshot_relboost_utility_semtrace`
- `moonshot_relboost_semantic_ortho`
- `moonshot_relboost_skipsemantic`

## Quick Screen

Source: `moonshot_round5_quick/summary.json`

- `moonshot_relboost_skipsemantic` was the only clear winner.
- The other four variants were effectively flat or slightly worse than `moonshot_retnet_relboost`.

## Verification Result

Source: `moonshot_round5_verify/summary.json`

- `moonshot_relboost_skipsemantic`
  - best val loss: `3.148431598002372`
  - token accuracy: `0.18622110322728314`
  - runtime: `61.790138300013496s`
- `moonshot_retnet_relboost`
  - best val loss: `3.1546783746202904`
  - token accuracy: `0.18368810559243154`
  - runtime: `66.39141859998927s`

## Native Probes

Source: `moonshot_round5_native.json`

- `async_bind`
  - `moonshot_retnet_relboost`: `0.6898617347081503`
  - `moonshot_relboost_skipsemantic`: `0.6903479297955831`
- `role_completion`
  - `moonshot_retnet_relboost`: `0.7055209477742513`
  - `moonshot_relboost_skipsemantic`: `0.7055214047431946`

So the native-task change is negligible: a tiny async regression and an effectively tied role-completion result.

## Decision

Promote `moonshot_relboost_skipsemantic` as the new overall winner.

Reason:

- lower validation loss
- faster runtime
- higher token accuracy
- native-task behavior stayed essentially flat

## Takeaway

The useful new idea here is not more routing gates. It is semantic rehearsal of skipped chunks so the cheap path still leaves something meaningful behind for the next memory update.
