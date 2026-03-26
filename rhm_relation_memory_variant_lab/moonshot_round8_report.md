# Moonshot Round 8

## Goal

Explore whether the current `moonshot_relboost_skipsemantic` winner can be improved by making skipped-chunk memory contents more useful rather than adding more admission control.

This round targeted five new trace families:

- reweaving traces for information that appears to be lost between updates
- anti-conflict traces that suppress stale or contradictory memory content
- episodic surprise traces for rare high-surprise chunks
- retrieval-consistency traces for stable read patterns
- innovation traces for semantically novel residual content

## Variants

Primary screen:

- `moonshot_skipsemantic_reweave`
- `moonshot_skipsemantic_antitrace`
- `moonshot_skipsemantic_episodic`
- `moonshot_skipsemantic_consistency`
- `moonshot_skipsemantic_innovation`

Focused follow-up:

- `moonshot_skipsemantic_antitrace_episodic`
- `moonshot_skipsemantic_antitrace_consistency`

## Quick Screen

Artifacts:

- `moonshot_round8_quick/summary.json`

Best primary challenger:

- `moonshot_skipsemantic_antitrace`

Quick comparison vs current winner `moonshot_relboost_skipsemantic`:

- loss `3.2652733793 -> 3.2640728296`
- token accuracy `0.1635461967 -> 0.1639124132`
- runtime `63.91s -> 64.15s`

Interpretation:

- anti-conflict memory cleanup was the only clearly useful single mechanism
- reweave, consistency, innovation, and episodic-only traces were all weaker than anti-trace
- the gain was still too small to trust without rerun

## Follow-Up Merge

Artifacts:

- `moonshot_round8_combo_quick/summary.json`

Best merged challenger:

- `moonshot_skipsemantic_antitrace_episodic`

Quick comparison vs current winner:

- loss `3.2652733793 -> 3.2640651355`
- token accuracy `0.1635461967 -> 0.1639276722`
- runtime `63.91s -> 64.78s`

Interpretation:

- adding a light episodic-surprise trace on top of anti-trace was slightly better than anti-trace alone
- the gain remained very small and came with additional runtime cost

## Verification

Artifacts:

- `moonshot_round8_verify/summary.json`
- `moonshot_round8_combo_verify/summary.json`

Single-mechanism verify:

- `moonshot_relboost_skipsemantic`
  - loss `3.1484315980`
  - token accuracy `0.1862211032`
  - runtime `66.16s`
- `moonshot_skipsemantic_antitrace`
  - loss `3.1474989324`
  - token accuracy `0.1862516213`
  - runtime `66.23s`

Merged verify:

- `moonshot_relboost_skipsemantic`
  - loss `3.1484315980`
  - token accuracy `0.1862211032`
  - runtime `66.35s`
- `moonshot_skipsemantic_antitrace_episodic`
  - loss `3.1474441517`
  - token accuracy `0.1862211032`
  - runtime `67.42s`

Interpretation:

- both challengers held a tiny loss improvement
- neither produced a meaningful token-accuracy gain
- both were slower than the current winner

## Native Probes

Artifacts:

- `moonshot_round8_native.json`
- `moonshot_round8_combo_native.json`

Results:

- `antitrace`
  - `async_bind` slightly worse
  - `role_completion` slightly better
- `antitrace_episodic`
  - `async_bind` slightly worse
  - `role_completion` slightly better

Interpretation:

- native-task movement was effectively flat
- the new traces did not unlock a new relational regime

## Decision

No promotion.

Keep `moonshot_relboost_skipsemantic` pinned as the current best overall architecture.

## Takeaway

The most promising new signal in this round was explicit conflict cleanup inside memory, not deeper persistence or broader novelty tracing. That is useful, but the effect size is still too small to justify replacing the current champion. The next likely win should come from stronger memory-content shaping or readout utility, not from adding more weak auxiliary traces.
