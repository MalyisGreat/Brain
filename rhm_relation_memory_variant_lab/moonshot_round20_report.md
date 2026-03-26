# Moonshot Round 20

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- test a genuinely new mechanism instead of another scalar role tweak
- add a dedicated persistent role trace that updates from `role_summary`
- see whether an explicit role-memory path can improve structured role behavior without giving back LM quality

New mechanism:

- `role_trace`
  - updated separately from the generic hidden memory
  - driven by relation-gated `role_summary`
  - projected back into the role/completion path

New variants:

- `moonshot_compresscache_roletrace_lite`
- `moonshot_compresscache_factorutility_roletrace`
- `moonshot_compresscache_factorutility_roletrace_bridge`
- `moonshot_compresscache_factorutility_roletrace_patch`
- `moonshot_compresscache_roleslot_moon`

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round20_research\summary.json)

8-update FineWeb LM:

- `moonshot_compresscache_factorutility_roletrace_patch`: `3.2748306`
- `moonshot_compresscache_factorutility_roletrace_bridge`: `3.2749991`
- `moonshot_compresscache_factorutility_roletrace`: `3.2753266`
- `moonshot_compresscache_factorutility`: `3.2770685`
- `moonshot_skipsemantic_compresscache`: `3.3009092`
- `moonshot_compresscache_roletrace_lite`: `3.3013735`
- `moonshot_compresscache_roleslot_moon`: `3.3046761`

Short native probes:

- best `role_completion`: `moonshot_compresscache_factorutility_roletrace_bridge` at `0.6959516`
- base `moonshot_skipsemantic_compresscache`: `0.6966347`
- best `async_bind`: `moonshot_skipsemantic_compresscache` at `0.6943198`

Screen conclusion:

- the explicit role-trace family improved the short `role_completion` probe relative to both the base and plain `factorutility`
- `roletrace_patch` had the best LM loss
- `roleslot_moon` was too heavy and destabilized the role probe

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round20_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_compresscache_factorutility_roletrace_patch`: loss `3.1325579`, acc `0.2042878`, runtime `64.51s`
- `moonshot_compresscache_factorutility_roletrace_bridge`: loss `3.1327841`, acc `0.2040742`, runtime `63.52s`
- `moonshot_compresscache_factorutility_roletrace`: loss `3.1331500`, acc `0.2041657`, runtime `62.84s`
- `moonshot_compresscache_factorutility`: loss `3.1338647`, acc `0.2044862`, runtime `62.12s`
- `moonshot_skipsemantic_compresscache`: loss `3.1609392`, acc `0.2019532`, runtime `67.16s`

Verification conclusion:

- the role-trace family clearly preserved the LM-side win
- `roletrace_patch` was the best quality variant
- `roletrace_bridge` was the best speed/quality compromise inside the new family

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round20_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.2962289`
  - TinyStories `4.2439607`
- `moonshot_compresscache_factorutility_roletrace_patch`
  - FineWeb `4.3180398`
  - TinyStories `4.2723205`
- `moonshot_compresscache_factorutility_roletrace_bridge`
  - FineWeb `4.3183541`
  - TinyStories `4.2723649`
- `moonshot_compresscache_factorutility_roletrace`
  - FineWeb `4.3189758`
  - TinyStories `4.2730766`
- `moonshot_compresscache_factorutility`
  - FineWeb `4.3198421`
  - TinyStories `4.2787972`

Native shuffled-label gaps:

- base `moonshot_skipsemantic_compresscache`
  - `async_bind` gap `0.0`
  - `role_completion` gap effectively `0`
- `roletrace_patch`
  - `async_bind` gap `0.0`
  - `role_completion` gap `-0.015625`
- `roletrace_bridge`
  - `async_bind` gap `0.0`
  - `role_completion` gap `-0.015625`
- `roletrace`
  - `async_bind` gap `0.0`
  - `role_completion` gap `-0.015625`

Robustness conclusion:

- the apparent round-20 gain did not survive the multi-seed short audit
- the explicit role-trace family was worse than the pinned base on robust LM
- the native probes were too weak or unstable to support any promotion

## Decision

No promotion.

Reason:

- the new mechanism looked promising on the shared screen and harder single-seed verify
- but it failed the robust gate
- no candidate beat the current champion on the reliable evaluation surface

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 20 Taught Us

- a dedicated role trace is a real architectural idea, not just another coefficient tweak
- it can improve the short `role_completion` proxy on a quick screen
- but it is not yet stable enough to trust under the current robust evaluation surface
- the bigger issue is now benchmark quality: the shuffled-label native gaps collapsed for every model, including the pinned base
- the next productive step is likely either:
  - build a stronger structured-role benchmark that does not collapse under short multi-seed runs
  - or test the role-trace family on a longer robust schedule instead of another short 4-update audit
