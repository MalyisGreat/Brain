# Moonshot Round 21

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- extend the explicit role-trace idea from round 20
- let persistent role state influence the next read query instead of only the post-read completion path
- test whether a role-slot query path can preserve structured behavior while keeping the text-side gain

New mechanism:

- `role_trace_query`
  - projects the persistent role trace into hidden space
  - injects it into the next read query before cell lookup

New variants:

- `moonshot_compresscache_rolequery_lite`
- `moonshot_compresscache_factorutility_rolequery`
- `moonshot_compresscache_factorutility_rolequery_bridge`
- `moonshot_compresscache_factorutility_rolequery_patch`
- `moonshot_compresscache_roleslot_query_moon`

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round21_research\summary.json)

8-update FineWeb LM:

- `moonshot_compresscache_factorutility_rolequery_patch`: `3.2748427`
- `moonshot_compresscache_factorutility_rolequery_bridge`: `3.2750208`
- `moonshot_compresscache_factorutility_rolequery`: `3.2752026`
- `moonshot_compresscache_factorutility`: `3.2770685`
- `moonshot_skipsemantic_compresscache`: `3.3009092`
- `moonshot_compresscache_rolequery_lite`: `3.3017174`
- `moonshot_compresscache_roleslot_query_moon`: `3.3056031`

Short native probes:

- best `role_completion`: `moonshot_compresscache_factorutility_rolequery_patch` at `0.6957833`
- best `async_bind`: `moonshot_skipsemantic_compresscache` at `0.6943198`

Screen conclusion:

- the query-aware role-slot family preserved the same short role-probe gain from round 20
- `rolequery_patch` was the best LM + role-completion compromise on the quick screen
- the heavier moonshot variant again hurt the role probe

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round21_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_compresscache_factorutility_rolequery_patch`: loss `3.1323910`, acc `0.2041047`, runtime `65.29s`
- `moonshot_compresscache_factorutility_rolequery_bridge`: loss `3.1329113`, acc `0.2039979`, runtime `64.11s`
- `moonshot_compresscache_factorutility`: loss `3.1338647`, acc `0.2044862`, runtime `61.33s`
- `moonshot_skipsemantic_compresscache`: loss `3.1609392`, acc `0.2019532`, runtime `66.28s`

Verification conclusion:

- the role-slot query path preserved the text-side improvement over the pinned base
- `rolequery_patch` was the best quality variant
- neither finalist beat the raw `factorutility` scaffold on speed

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round21_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.2962289`
  - TinyStories `4.2439607`
- `moonshot_compresscache_factorutility_rolequery_patch`
  - FineWeb `4.3176370`
  - TinyStories `4.2723759`
- `moonshot_compresscache_factorutility_rolequery_bridge`
  - FineWeb `4.3181537`
  - TinyStories `4.2724459`
- `moonshot_compresscache_factorutility`
  - FineWeb `4.3198421`
  - TinyStories `4.2787972`

Native shuffled-label gaps:

- base `moonshot_skipsemantic_compresscache`
  - `async_bind` gap `0.0`
  - `role_completion` gap effectively `0`
- `rolequery_patch`
  - `async_bind` gap `0.0`
  - `role_completion` gap `-0.015625`
- `rolequery_bridge`
  - `async_bind` gap `0.0`
  - `role_completion` gap `-0.015625`

Robustness conclusion:

- the query-aware role-slot family did not survive the robust gate
- both finalists were worse than the pinned base on robust LM
- the native shuffled-label audit is still too collapsed to support promotion

## Decision

No promotion.

Reason:

- the new mechanism produced a real quick-screen signal
- but it failed the multi-seed robust surface
- no candidate beat the pinned base on the evaluation that currently matters most

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 21 Taught Us

- role-slot query injection is a legitimate architectural variation, not just another scalar gate
- it improves the same short structured proxy as the plain role-trace family
- but it still does not translate into a robust win
- the benchmark problem is now dominant: the current native robustness surface is too weak to resolve these fine-grained structured-memory changes reliably
