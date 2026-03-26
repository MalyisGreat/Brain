# Moonshot Round 18

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- start from the strongest new challenger from round 17: `factorutility`
- try to recover structured role behavior without giving back the LM and speed gains
- test five narrow variants instead of another broad moonshot family

New variants:

- `moonshot_compresscache_factorutility_rolepreserve`
- `moonshot_compresscache_factorutility_proto`
- `moonshot_compresscache_factorutility_bridge`
- `moonshot_compresscache_factorutility_orthorole`
- `moonshot_compresscache_factorutility_checkpoint_moon`

Research context:

- [RetNet](https://arxiv.org/abs/2307.08621)
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Titans](https://arxiv.org/abs/2501.00663)
- [Compressive Transformers](https://arxiv.org/abs/1911.05507)

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round18_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_factorutility_rolepreserve`: `3.2767137`
- `moonshot_compresscache_factorutility_checkpoint_moon`: `3.2769149`
- `moonshot_compresscache_factorutility_bridge`: `3.2771947`
- `moonshot_compresscache_factorutility_proto`: `3.2774124`
- `moonshot_compresscache_factorutility_orthorole`: `3.2775616`

Screen conclusion:

- all five variants beat the pinned base on LM loss
- `rolepreserve` was the best screen winner
- but none of them improved the short native `role_completion` probe

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round18_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.32s`
- `moonshot_compresscache_factorutility_rolepreserve`: loss `3.1331393`, acc `0.1890440`, runtime `62.50s`
- `moonshot_compresscache_factorutility_bridge`: loss `3.1337487`, acc `0.1889982`, runtime `61.66s`
- `moonshot_compresscache_factorutility_checkpoint_moon`: loss `3.1339646`, acc `0.1890593`, runtime `61.71s`

Verification conclusion:

- the new `factorutility` family clearly preserved the LM win
- all three finalists beat the base on:
  - loss
  - token accuracy
  - runtime
- `rolepreserve` had the best loss
- `bridge` and `checkpoint_moon` were slightly faster

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round18_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.186605`
  - TinyStories `4.161111`
- `moonshot_compresscache_factorutility_rolepreserve`
  - FineWeb `4.170473`
  - TinyStories `4.146149`
- `moonshot_compresscache_factorutility_bridge`
  - FineWeb `4.170243`
  - TinyStories `4.146365`
- `moonshot_compresscache_factorutility_checkpoint_moon`
  - FineWeb `4.170432`
  - TinyStories `4.146842`

Structured-native behavior:

- all three variants kept the current `async_bind` clean-vs-shuffled gap
- all three collapsed the `role_completion` clean-vs-shuffled gap to `0`

Robustness conclusion:

- the new family is real on text
- the best robust challenger is `moonshot_compresscache_factorutility_bridge`
- but none of the variants solved the actual objective of the round, which was restoring role-structured behavior

## Decision

No promotion.

Reason:

- the robust LM gain is still too small to justify replacing the pinned winner
- and the structured role signal got weaker, not stronger

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 18 Taught Us

- `factorutility` is still the strongest alternative base in this lab
- small role-preserving edits did not recover structured role behavior
- the next likely win is not another tiny role patch
- the next likely win is either:
  - redesigning the role probe so it actually stresses the memory we care about
  - or building a stronger explicit role-addressing path on top of the faster `factorutility` scaffold
