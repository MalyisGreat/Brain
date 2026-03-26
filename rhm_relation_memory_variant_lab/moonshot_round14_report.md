# Moonshot Round 14

Base winner entering the round: `moonshot_skipsemantic_compresscache`

New idea family:

- `moonshot_compresscache_sparsecombo`
- `moonshot_compresscache_orthodelta`
- `moonshot_compresscache_preservebridge`
- `moonshot_compresscache_reconstruct`
- `moonshot_compresscache_sparsecombo_reconstruct`

Research direction:

- Keep the `compresscache` base intact.
- Make the edit path cheaper and more selective.
- Test whether the last round’s edit gains came from better edits or simply from doing more work.

## Round-14 Research Sweep

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round14_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_sparsecombo`: `3.2846391`
- `moonshot_compresscache_orthodelta`: `3.2852694`
- `moonshot_compresscache_preservebridge`: `3.2853535`
- `moonshot_compresscache_reconstruct`: `3.2863994`
- `moonshot_compresscache_sparsecombo_reconstruct`: `3.2841999`

Early conclusion:

- `sparsecombo_reconstruct` was the best LM challenger.
- `preservebridge` was the cleanest lighter-weight native challenger.
- `reconstruct` alone was not enough.

## Harder Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round14_verify_lm\summary.json)
- [native verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round14_verify_native.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.84s`
- `moonshot_compresscache_sparsecombo_reconstruct`: loss `3.1400985`, acc `0.1869535`, runtime `72.00s`
- `moonshot_compresscache_sparsecombo`: loss `3.1407248`, acc `0.1868925`, runtime `70.94s`
- `moonshot_compresscache_preservebridge`: loss `3.1416215`, acc `0.1866941`, runtime `68.44s`

Native probes:

- `async_bind` best loss:
  - base `0.6901885`
  - sparsecombo_reconstruct `0.6901923`
  - sparsecombo `0.6901777`
  - preservebridge `0.6901550`

- `role_completion` best loss:
  - base `0.7061277`
  - sparsecombo_reconstruct `0.7061199`
  - sparsecombo `0.7061199`
  - preservebridge `0.7061078`

## Decision

No promotion.

Reason:

- `sparsecombo_reconstruct` is the best language-loss variant from this round.
- But it is materially slower than the pinned base.
- `preservebridge` is the best balanced challenger, but the overall gain is still too small.

Current pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 14 Taught Us

- The cheap selective-edit family is real.
- Reconstruction is only useful when paired with selective editing.
- `preservebridge` is the cleanest low-damage edit path so far.
- The remaining problem is still the same: language-loss gains are coming with too much extra edit-time cost.

## Best Next Direction

The next likely win is a hybrid:

- start from `preservebridge`,
- add only the lightest reconstruct term,
- and keep the selective edit gate strict enough that the cheap path stays dominant.
