# Moonshot Round 12

Base winner entering the round: `moonshot_skipsemantic_compresscache`

New idea family:

- `moonshot_compresscache_rewrite`
- `moonshot_compresscache_patch`
- `moonshot_compresscache_erase`
- `moonshot_compresscache_bridgedelta`
- `moonshot_compresscache_rewritepatch`

Research direction:

- Move beyond passive cache helpers.
- Test whether selective memory editing improves the chunked memory path:
  - rewrite stale memory when current content differs meaningfully,
  - patch memory with read-conditioned semantic corrections,
  - erase stale content when consistency drops,
  - use bridge-delta correction from retrieval state,
  - and try one combined rewrite+patch challenger.

## Round-12 Research Sweep

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round12_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_rewrite`: `3.2866737`
- `moonshot_compresscache_patch`: `3.2870363`
- `moonshot_compresscache_erase`: `3.2867465`
- `moonshot_compresscache_bridgedelta`: `3.2865794`
- `moonshot_compresscache_rewritepatch`: `3.2845539`

Early conclusion:

- `rewritepatch` is the best new signal.
- `bridgedelta` is the best speed-oriented challenger.
- Pure `patch` was too weak.

## Harder Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round12_verify_lm\summary.json)
- [native verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round12_verify_native.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.72s`
- `moonshot_compresscache_rewritepatch`: loss `3.1415961`, acc `0.1867399`, runtime `68.75s`
- `moonshot_compresscache_bridgedelta`: loss `3.1429823`, acc `0.1865263`, runtime `67.31s`

Native probes:

- `async_bind` best loss:
  - base `0.6901885`
  - rewritepatch `0.6901761`
  - bridgedelta `0.6901524`
- `role_completion` best loss:
  - base `0.7061277`
  - rewritepatch `0.7060728`
  - bridgedelta `0.7061087`

## Decision

No promotion.

Reason:

- `rewritepatch` is the best new overall challenger.
- It improves LM loss and both native probes.
- But the gain is still small, about `0.13%` on the harder LM rerun, and it is slower than the pinned base.

Current pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 12 Taught Us

- Selective memory editing is a better direction than standalone auxiliary traces.
- Rewrite+patch is stronger than either mechanism alone.
- Bridgedelta is a real lighter-weight signal and worth keeping as a fallback.
- Erase-only logic is not enough; it helps most when paired with constructive edits.

## Best Next Direction

The next strong mutation should stay on the memory-edit path:

- keep `compresscache` as the base,
- combine lightweight bridge-delta correction with a more selective rewrite/patch path,
- and make the edit path conditional enough to preserve the current runtime profile.
