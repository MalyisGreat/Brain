# Moonshot Round 15

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Research intent:

- keep the robust `compresscache` base
- try five selective-edit and memory-utility mutations
- screen on the shared FineWeb LM + native probes
- verify only the finalists on a harder LM run
- do not promote anything without a small robustness rerun

New variants:

- `moonshot_compresscache_preservebridge_lite`
- `moonshot_compresscache_semanticrepair`
- `moonshot_compresscache_budgetutility`
- `moonshot_compresscache_protoedit`
- `moonshot_compresscache_bridgepatch`

The ideas were shaped by the same efficient-memory line that has been most useful for this lab:

- [RetNet](https://arxiv.org/abs/2307.08621)
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Titans](https://arxiv.org/abs/2501.00663)
- [Compressive Transformers](https://arxiv.org/abs/1911.05507)

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round15_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_budgetutility`: `3.2776504`
- `moonshot_compresscache_bridgepatch`: `3.2837383`
- `moonshot_compresscache_preservebridge_lite`: `3.2846275`
- `moonshot_compresscache_semanticrepair`: `3.2851456`
- `moonshot_compresscache_protoedit`: `3.2854838`

Screen conclusion:

- `budgetutility` was the strongest overall screen winner.
- `bridgepatch` was the best pure edit-path challenger.
- `semanticrepair` had the cleanest role-completion signal.

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round15_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.70s`
- `moonshot_compresscache_budgetutility`: loss `3.1443020`, acc `0.1868162`, runtime `68.50s`
- `moonshot_compresscache_bridgepatch`: loss `3.1419538`, acc `0.1868009`, runtime `69.00s`
- `moonshot_compresscache_semanticrepair`: loss `3.1432448`, acc `0.1865415`, runtime `69.80s`

Verification conclusion:

- all three challengers beat the base on single-seed FineWeb loss
- `bridgepatch` had the best single-seed LM loss
- `budgetutility` had the best accuracy of the finalists
- none of them was faster than the base

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round15_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.1866050`
  - TinyStories `4.1611112`
- `moonshot_compresscache_bridgepatch`
  - FineWeb `4.1850786`
  - TinyStories `4.1583255`
- `moonshot_compresscache_budgetutility`
  - FineWeb `4.1596100`
  - TinyStories `4.1395890`
- `moonshot_compresscache_semanticrepair`
  - FineWeb `4.1892360`
  - TinyStories `4.1615711`

Reward-hacking guardrails:

- all finalists still generalized to TinyStories
- all finalists stayed above the current shuffled-label controls on native tasks
- `budgetutility` was the only challenger with a materially larger `role_completion` clean-vs-shuffled gap than the base

Robustness conclusion:

- `budgetutility` is the only round-15 challenger that improved both text domains in the robustness audit
- `bridgepatch` still looks like a real idea, but its robust gain was smaller
- `semanticrepair` did not hold up under the audit

## Decision

No promotion.

Reason:

- `moonshot_compresscache_budgetutility` is the best new signal from round 15.
- But the robust improvement is still too small to justify changing the pinned winner.
- The current lab standard is to avoid promoting fragile sub-1% gains.

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 15 Taught Us

- utility-shaped memory is the strongest new direction from this batch
- cheap bridge-assisted editing is still a valid secondary path
- chunk-prototype edits did not pay for themselves here
- the next likely win is a narrow hybrid:
  - keep the `compresscache` base
  - borrow only the utility weighting that survived the robustness pass
  - avoid adding a heavier edit stack unless it also preserves speed
