# Moonshot Round 9

## Goal

Explore hidden-vector memory-content mutations that are safer than direct role-memory rewrites and test whether any of them beat the current winner `moonshot_relboost_skipsemantic`.

This round targeted five new ideas:

- `moonshot_skipsemantic_resid`
- `moonshot_skipsemantic_repairtrace`
- `moonshot_skipsemantic_skipreplay`
- `moonshot_skipsemantic_utilitytrace`
- `moonshot_skipsemantic_residrepair`

## New Ideas

- Residual trace:
  Track the delta between the current chunk state and the previous memory state, then feed that residual back into memory/query formation.
- Repair trace:
  Track the mismatch between `completion_state` and `read_key` and let that act as a soft corrective memory signal.
- Skip replay:
  When a chunk is skipped, replay a lightweight blend of the last structured read back into the semantic trace.
- Utility trace:
  Accumulate a slow hidden trace of memory states that are both readable and useful, then reuse it later.
- Residual + repair combo:
  Combine the residual and repair signals with a lighter replay path.

## Research Sweep

Artifacts:

- `moonshot_round9_research/summary.json`

Overall ranking by the shared score:

1. `moonshot_skipsemantic_utilitytrace`
2. `moonshot_relboost_skipsemantic`
3. `moonshot_skipsemantic_skipreplay`
4. `moonshot_skipsemantic_residrepair`
5. `moonshot_skipsemantic_repairtrace`
6. `moonshot_skipsemantic_resid`

Best sweep challenger:

- `moonshot_skipsemantic_utilitytrace`

Sweep comparison vs current winner:

- LM loss `3.2915300 -> 3.2895429`
- async bind loss `0.6903479 -> 0.6901749`
- role completion loss `0.7055214 -> 0.7060762`

Interpretation:

- The only clearly useful new signal was utility-weighted hidden memory rehearsal.
- Skip replay was directionally okay, but not better overall.
- Residual and repair signals by themselves were too weak.
- The combined residual+repair variant did not beat the simpler utility-trace idea.

## Harder Head-To-Head

Artifacts:

- `moonshot_round9_verify_lm/summary.json`
- `moonshot_round9_verify_native.json`

LM verification at 10 updates:

- `moonshot_relboost_skipsemantic`
  - loss `3.1484316`
  - token accuracy `0.1862211`
  - runtime `65.18s`
- `moonshot_skipsemantic_utilitytrace`
  - loss `3.1471464`
  - token accuracy `0.1859007`
  - runtime `66.16s`

Native verification:

- `async_bind`
  - current winner `0.6903479`
  - utilitytrace `0.6901749`
- `role_completion`
  - current winner `0.7055214`
  - utilitytrace `0.7060762`

Interpretation:

- Utilitytrace held a tiny LM-loss improvement.
- It got slightly slower.
- It slightly lost token accuracy.
- It slightly improved async binding.
- It slightly hurt role completion.

## Decision

No promotion.

Keep `moonshot_relboost_skipsemantic` pinned as the current best overall architecture.

## Takeaway

This round reinforces the same pattern as the last few: the architecture still benefits more from better memory-content shaping than from extra routing control. The utility-trace idea is real, but the gain is too small and too mixed to justify replacing the current winner.
