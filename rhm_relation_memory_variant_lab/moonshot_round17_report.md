# Moonshot Round 17

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- keep chasing cheaper but stronger memory updates
- combine the best parts of round 16:
  - utility-shaped memory
  - factorized sparse chunk updates
- include one more speculative "forgetting" variant and one more moonshot bridge hybrid
- keep the same guarded process:
  - shared screen
  - harder LM rerun
  - robustness audit before any promotion

New variants:

- `moonshot_compresscache_factorrepair`
- `moonshot_compresscache_factorutility`
- `moonshot_compresscache_surpriserepair`
- `moonshot_compresscache_forgetrepair`
- `moonshot_compresscache_factorbridge_moon`

Research context:

- [RetNet](https://arxiv.org/abs/2307.08621)
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Titans](https://arxiv.org/abs/2501.00663)
- [Compressive Transformers](https://arxiv.org/abs/1911.05507)

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round17_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_factorrepair`: `3.2733563`
- `moonshot_compresscache_factorbridge_moon`: `3.2735373`
- `moonshot_compresscache_factorutility`: `3.2783512`
- `moonshot_compresscache_surpriserepair`: `3.2790281`
- `moonshot_compresscache_forgetrepair`: `3.2847762`

Screen conclusion:

- `factorrepair` was the best early shared-score variant
- `factorbridge_moon` was the closest moonshot challenger
- `factorutility` was the fastest strong candidate and worth a harder rerun

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round17_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.28s`
- `moonshot_compresscache_factorutility`: loss `3.1353277`, acc `0.1887388`, runtime `61.18s`
- `moonshot_compresscache_factorbridge_moon`: loss `3.1391199`, acc `0.1866178`, runtime `62.97s`
- `moonshot_compresscache_factorrepair`: loss `3.1399727`, acc `0.1865415`, runtime `63.08s`

Verification conclusion:

- `factorutility` was the strongest single-seed result from this round
- it beat the pinned base on:
  - loss
  - token accuracy
  - runtime
- `factorbridge_moon` was the strongest moonshot challenger

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round17_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.186605`
  - TinyStories `4.161111`
- `moonshot_compresscache_factorutility`
  - FineWeb `4.169752`
  - TinyStories `4.146591`
- `moonshot_compresscache_factorbridge_moon`
  - FineWeb `4.170421`
  - TinyStories `4.146976`
- `moonshot_compresscache_factorrepair`
  - FineWeb `4.172260`
  - TinyStories `4.147783`

Native-task reward-hacking guardrails:

- all variants still generalized to TinyStories
- none tripped the current anti-hacking flags
- `factorutility` kept the current `async_bind` clean-vs-shuffled gap
- but its `role_completion` clean-vs-shuffled gap weakened to `0`

Robustness conclusion:

- `factorutility` is the best overall challenger from round 17
- it is the first clear case where the same variant improved:
  - shared screen
  - harder LM rerun
  - cross-domain robustness
  - runtime
- but the robust loss gain is still below the lab’s current promotion threshold
- and the structured `role_completion` signal weakened too much to call it a clean overall replacement

## Decision

No promotion.

Reason:

- `factorutility` is a real improvement direction
- but the robust LM gain is still too small
- and the structured-native side got weaker

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 17 Taught Us

- factorized sparse chunk updates are still the best efficiency path
- utility-shaped memory remains the best quality direction
- `factorutility` is the best hybrid so far
- the next likely win is not a broader moonshot stack
- the next likely win is a narrow correction:
  - keep `factorutility`
  - recover role-structured behavior
  - do not give back the speed gain
