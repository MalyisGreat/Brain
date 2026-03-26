# Moonshot Round 2

## Goal

Look for a more novel compute base on top of the `moonshot_celllite_delta` champion without regressing the short FineWeb language-learning probe.

## Variants Tested

- `moonshot_delta_transport_hybrid`
- `moonshot_retnet_chunk`
- `moonshot_confdelta`
- `moonshot_hopdelta`
- `moonshot_fused_lowrank_delta`

## Quick Screen

Source: `moonshot_round2_quick/summary.json`

- `moonshot_fused_lowrank_delta` had the best quick loss.
- `moonshot_retnet_chunk` had the best speed and still improved loss over the champion.
- `moonshot_confdelta`, `moonshot_hopdelta`, and `moonshot_delta_transport_hybrid` were not strong enough to verify further as promotion candidates.

## Verification Result

Source: `moonshot_round2_verify/summary.json`

- `moonshot_retnet_chunk`
  - best val loss: `3.2022035078697875`
  - runtime: `58.56546509999316s`
  - token accuracy: `0.1590600442511635`
- `moonshot_celllite_delta`
  - best val loss: `3.2070918520737304`
  - runtime: `63.755149500007974s`
  - token accuracy: `0.1590142671854734`
- `moonshot_fused_lowrank_delta`
  - best val loss: `3.2077579896983197`
  - runtime: `62.87984939999296s`
  - token accuracy: `0.15895323109788662`

## Native Probes

Source: `moonshot_round2_native.json`

- `moonshot_retnet_chunk` stayed in the same range as the compute champion on `async_bind` and `role_completion`.
- `moonshot_fused_lowrank_delta` was slightly better on the two native probes, but it lost on the primary compute-base objective.

## Decision

Promote `moonshot_retnet_chunk` as the new compute-base champion.

Reason:

- lower verification loss than `moonshot_celllite_delta`
- faster runtime than `moonshot_celllite_delta`
- essentially flat token accuracy
- native-task behavior did not collapse

## Remaining Weakness

This promotion is specifically for the compute-base objective. The architecture still needs a separate pass to improve relational/native-task behavior without giving back the speed win.
