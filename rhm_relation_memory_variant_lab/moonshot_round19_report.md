# Moonshot Round 19

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- test whether the faster `factorutility` scaffold can recover structured role behavior
- use explicit role-addressing mutations instead of adding more generic trace memory
- reject any candidate that improves LM but still collapses the role probe under robustness

New variants:

- `moonshot_compresscache_factorutility_contrastrole`
- `moonshot_compresscache_factorutility_lowrankrole`
- `moonshot_compresscache_factorutility_orthocontrast`
- `moonshot_compresscache_factorutility_rolefloor`
- `moonshot_compresscache_factorutility_rolemoon`

Research direction for this round:

- explicit role addressing
- contrastive reads against foil cells
- low-rank role scoring
- stronger on-demand relation activation
- orthogonalized semantic and role pathways

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round19_research\summary.json)

8-update FineWeb LM:

- `moonshot_compresscache_factorutility_orthocontrast`: `3.2777465`
- `moonshot_compresscache_factorutility_contrastrole`: `3.2779846`
- `moonshot_compresscache_factorutility_rolefloor`: `3.2781702`
- `moonshot_compresscache_factorutility`: `3.2783512`
- `moonshot_skipsemantic_compresscache`: `3.2879165`

Short native probes:

- best `async_bind`: `moonshot_compresscache_factorutility_contrastrole` at `0.6897646`
- best `role_completion`: `moonshot_skipsemantic_compresscache` at `0.7061277`

Screen conclusion:

- three role-addressed variants beat the raw `factorutility` scaffold on LM loss
- none of them beat the pinned base on `role_completion`
- the heavier `rolemoon` and `lowrankrole` variants were clear misses

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round19_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_compresscache_factorutility_rolefloor`: loss `3.1346521`, acc `0.1886625`, runtime `61.90s`
- `moonshot_compresscache_factorutility_contrastrole`: loss `3.1348202`, acc `0.1887388`, runtime `63.41s`
- `moonshot_compresscache_factorutility_orthocontrast`: loss `3.1348910`, acc `0.1887388`, runtime `64.32s`
- `moonshot_compresscache_factorutility`: loss `3.1353277`, acc `0.1887388`, runtime `62.23s`
- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `68.65s`

Verification conclusion:

- the role-addressed family clearly preserved the text-side gain
- `rolefloor` had the best LM loss and was faster than the pinned base
- but the LM win alone was not enough to justify promotion

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round19_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.1866050`
  - TinyStories `4.1611112`
- `moonshot_compresscache_factorutility_rolefloor`
  - FineWeb `4.1672599`
  - TinyStories `4.1442802`
- `moonshot_compresscache_factorutility_contrastrole`
  - FineWeb `4.1681355`
  - TinyStories `4.1452186`
- `moonshot_compresscache_factorutility_orthocontrast`
  - FineWeb `4.1689344`
  - TinyStories `4.1458183`
- `moonshot_compresscache_factorutility`
  - FineWeb `4.1697516`
  - TinyStories `4.1465907`

Structured-native behavior:

- base `moonshot_skipsemantic_compresscache`
  - `async_bind` clean-vs-shuffled gap `0.0208333`
  - `role_completion` clean-vs-shuffled gap `0.0052083`
- all four `factorutility`-based variants
  - `async_bind` clean-vs-shuffled gap `0.0208333`
  - `role_completion` clean-vs-shuffled gap effectively `0`

Robustness conclusion:

- the new family is robustly better on LM
- none of the variants recovered structured role behavior
- all of them still collapsed the role probe under shuffled-label audit

## Decision

No promotion.

Reason:

- the round succeeded on language loss and runtime
- but it failed the actual structured-memory objective
- the role probe collapse means the new variants are still not trustworthy replacements

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 19 Taught Us

- explicit role-addressing is not enough by itself
- the faster `factorutility` scaffold can absorb LM-friendly role signals without preserving actual role-structured behavior
- stronger role floors and contrastive reads help text prediction more than they help the structured probe
- the next likely win is not another role-weight tweak
- the next likely win is a more explicit role-memory path or a stronger role benchmark that forces the model to use that path
