# Moonshot Round 3

## Goal

Try a new set of more novel mutations on top of the `moonshot_retnet_chunk` compute-base winner and look for a variant that improves the actual architecture rather than only shifting the compute tradeoff.

## Variants Tested

- `moonshot_retnet_fusedpair`
- `moonshot_retnet_transportdelta`
- `moonshot_retnet_micromemory`
- `moonshot_retnet_relboost`
- `moonshot_retnet_condfloor`

## Quick Screen

Source: `moonshot_round3_quick/summary.json`

- `moonshot_retnet_relboost` was the clear quality leader.
- `moonshot_retnet_condfloor` was the clear speed leader.
- `moonshot_retnet_fusedpair` was a real borderline challenger and worth verification.
- `moonshot_retnet_transportdelta` and `moonshot_retnet_micromemory` were not strong enough to promote further.

## Verification Result

Source: `moonshot_round3_verify/summary.json`

- `moonshot_retnet_relboost`
  - best val loss: `3.1546783746202904`
  - token accuracy: `0.18368810559243154`
  - runtime: `65.68630149998353s`
- `moonshot_retnet_chunk`
  - best val loss: `3.2022035078697875`
  - token accuracy: `0.1590600442511635`
  - runtime: `59.635433199990075s`
- `moonshot_retnet_fusedpair`
  - best val loss: `3.1706778334872787`
  - token accuracy: `0.1604180971999695`
  - runtime: `59.40561300000991s`
- `moonshot_retnet_condfloor`
  - best val loss: `3.192185466713533`
  - token accuracy: `0.15921263447013045`
  - runtime: `53.71792899997672s`

## Native Probes

Source: `moonshot_round3_native.json`

Relative to `moonshot_retnet_chunk`:

- `moonshot_retnet_relboost`
  - better `async_bind` loss: `0.6898617347081503` vs `0.6964474121729533`
  - better `role_completion` loss: `0.7055209477742513` vs `0.7192138830820719`
- `moonshot_retnet_fusedpair`
  - roughly flat on `async_bind`
  - slightly better on `role_completion`
- `moonshot_retnet_condfloor`
  - roughly flat on `async_bind`
  - roughly flat to slightly worse on `role_completion`

## Decision

Promote `moonshot_retnet_relboost` as the new overall architecture winner.

Reason:

- first real step up on the shared language-loss benchmark
- materially better token accuracy
- also better on both short native relational probes

## Tradeoff

`moonshot_retnet_relboost` is slower than `moonshot_retnet_chunk`, so `moonshot_retnet_chunk` remains the compute-base fallback when speed matters more than absolute quality.
