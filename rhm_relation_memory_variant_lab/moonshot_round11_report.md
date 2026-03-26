# Moonshot Round 11

Base winner entering the round: `moonshot_skipsemantic_compresscache`

New idea family:

- `moonshot_compresscache_checkpoint`
- `moonshot_compresscache_bridge`
- `moonshot_compresscache_surprisecache`
- `moonshot_compresscache_poisonshield`
- `moonshot_compresscache_checkpointbridge`

Research direction:

- Keep the `compresscache` base intact.
- Add memory-content helpers instead of more admission gates.
- Test whether a lightweight checkpoint trace, retrieval bridge trace, or surprise-conditioned cache helps the chunked memory path reuse better information.

Primary sources consulted:

- RetNet: [https://arxiv.org/abs/2307.08621](https://arxiv.org/abs/2307.08621)
- Titans: [https://arxiv.org/abs/2501.00663](https://arxiv.org/abs/2501.00663)
- Memorizing Transformers: [https://arxiv.org/abs/2203.08913](https://arxiv.org/abs/2203.08913)

## Round-11 Research Sweep

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round11_research\summary.json)

Best 8-update LM loss:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_checkpointbridge`: `3.2863524`
- `moonshot_compresscache_surprisecache`: `3.2867356`
- `moonshot_compresscache_checkpoint`: `3.2868649`
- `moonshot_compresscache_bridge`: `3.2870162`
- `moonshot_compresscache_poisonshield`: `3.2878147`

Early conclusion:

- `checkpointbridge` was the best single challenger.
- `surprisecache` was the cleanest fallback.
- `poisonshield` did not matter enough.

## Harder Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round11_verify_lm\summary.json)
- [native verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round11_verify_native.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.25s`
- `moonshot_compresscache_checkpointbridge`: loss `3.1427456`, acc `0.1864652`, runtime `67.07s`
- `moonshot_compresscache_surprisecache`: loss `3.1439997`, acc `0.1863432`, runtime `66.57s`

Native probes:

- `async_bind` best loss:
  - base `0.6901885`
  - checkpointbridge `0.6902174`
  - surprisecache `0.6902229`
- `role_completion` best loss:
  - base `0.7061277`
  - checkpointbridge `0.7059991`
  - surprisecache `0.7059737`

## Decision

No promotion.

Reason:

- `checkpointbridge` improved LM loss by about `0.095%`, which is too small to treat as a stable upgrade.
- It also ran a bit slower than the pinned winner.
- Native-task changes were mixed and tiny.

Current pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 11 Taught Us

- Content-reuse helpers are still the right family to explore.
- A retrieval bridge trace is more useful than a pure checkpoint trace.
- Surprise-conditioned cache is also real, but the gain is still marginal.
- Poison shielding is too weak in the current regime and should not be a priority.

## Best Next Direction

The next promising mutation is not another pure trace. It should combine:

- the current `compresscache` semantic rehearsal path,
- a lighter bridge-style retrieval assist,
- and a more selective memory rewrite path so the bridge helps only when content actually changes.
