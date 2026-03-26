# Moonshot Round 13

Base winner entering the round: `moonshot_skipsemantic_compresscache`

New idea family:

- `moonshot_compresscache_orthopatch`
- `moonshot_compresscache_conflictrewrite`
- `moonshot_compresscache_preserveedit`
- `moonshot_compresscache_deltarepair`
- `moonshot_compresscache_selectivecombo`

Research direction:

- Keep the same compute base.
- Stop adding more traces.
- Test whether better memory edit rules improve quality:
  - orthogonal patching to avoid overwriting existing aligned memory,
  - conflict-driven rewrite,
  - preserve-first editing under low surprise,
  - delta repair from read state plus compressed/cache traces,
  - and one selective combo variant.

## Round-13 Research Sweep

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round13_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_orthopatch`: `3.2862424`
- `moonshot_compresscache_conflictrewrite`: `3.2860493`
- `moonshot_compresscache_preserveedit`: `3.2861586`
- `moonshot_compresscache_deltarepair`: `3.2855738`
- `moonshot_compresscache_selectivecombo`: `3.2829188`

Early conclusion:

- `selectivecombo` was the strongest LM challenger.
- `deltarepair` was the best cheaper challenger.
- `orthopatch` had the cleanest role-completion side signal.

## Harder Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round13_verify_lm\summary.json)
- [native verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round13_verify_native.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.26s`
- `moonshot_compresscache_selectivecombo`: loss `3.1391513`, acc `0.1870146`, runtime `71.57s`
- `moonshot_compresscache_deltarepair`: loss `3.1424400`, acc `0.1866636`, runtime `68.08s`
- `moonshot_compresscache_orthopatch`: loss `3.1427070`, acc `0.1867704`, runtime `68.17s`

Native probes:

- `async_bind` best loss:
  - base `0.6901885`
  - selectivecombo `0.6901727`
  - deltarepair `0.6901711`
  - orthopatch `0.6901739`

- `role_completion` best loss:
  - base `0.7061277`
  - selectivecombo `0.7061267`
  - deltarepair `0.7061051`
  - orthopatch `0.7060912`

## Decision

No promotion.

Reason:

- `selectivecombo` is the best new language-loss variant.
- It improves LM loss by about `0.21%` and token accuracy a bit.
- But it is about `8%` slower than the pinned base.
- The native gains are real but tiny.

Current pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 13 Taught Us

- Selective editing is stronger than passive tracing.
- The best edit path is not a single mechanism; it is a controlled combination.
- `deltarepair` is the strongest lighter-weight edit rule in this round.
- `orthopatch` is the cleanest low-damage role-completion helper.

## Best Next Direction

The next mutation should try to keep the `selectivecombo` gain while reducing its cost:

- start from `moonshot_compresscache_deltarepair`,
- add only the most useful part of the combo path,
- and make the extra edit logic conditional enough that the cheap path stays dominant.
