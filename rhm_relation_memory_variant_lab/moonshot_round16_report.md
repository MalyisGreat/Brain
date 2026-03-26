# Moonshot Round 16

Base winner entering the round:

- `moonshot_skipsemantic_compresscache`

Round intent:

- continue from the robust pinned base instead of chasing single-seed wins
- test five new utility- and edit-informed variants
- keep both a quality lens and a speed lens
- require a harder LM rerun plus a small robustness audit before considering promotion

New variants:

- `moonshot_compresscache_utilitybridge`
- `moonshot_compresscache_budgetrepair`
- `moonshot_compresscache_factorcache`
- `moonshot_compresscache_surprisebudget`
- `moonshot_compresscache_utilitybridge_reconstruct`

Research context:

- [RetNet](https://arxiv.org/abs/2307.08621)
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Titans](https://arxiv.org/abs/2501.00663)
- [Compressive Transformers](https://arxiv.org/abs/1911.05507)

## Shared Screen

Artifacts:

- [research summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round16_research\summary.json)

8-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: `3.2879165`
- `moonshot_compresscache_factorcache`: `3.2756022`
- `moonshot_compresscache_budgetrepair`: `3.2790405`
- `moonshot_compresscache_surprisebudget`: `3.2800820`
- `moonshot_compresscache_utilitybridge_reconstruct`: `3.2838269`
- `moonshot_compresscache_utilitybridge`: `3.2846600`

Screen conclusion:

- `factorcache` was the strongest overall screen winner
- `budgetrepair` was the strongest utility-shaped edit variant
- `surprisebudget` was a valid lighter moonshot, but not the leader

## Harder LM Verification

Artifacts:

- [LM verify](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round16_verify_lm\summary.json)

10-update FineWeb LM:

- `moonshot_skipsemantic_compresscache`: loss `3.1457244`, acc `0.1862821`, runtime `66.72s`
- `moonshot_compresscache_factorcache`: loss `3.1402969`, acc `0.1862516`, runtime `62.14s`
- `moonshot_compresscache_budgetrepair`: loss `3.1394726`, acc `0.1879149`, runtime `70.00s`
- `moonshot_compresscache_surprisebudget`: loss `3.1406280`, acc `0.1876860`, runtime `68.36s`

Verification conclusion:

- `budgetrepair` had the best loss and token accuracy
- `factorcache` had the best speed/loss balance and was faster than the base
- both are real candidates worth a robustness check

## Robustness Audit

Artifacts:

- [robustness summary](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\moonshot_round16_robustness\summary.json)

2-seed mean LM loss:

- base `moonshot_skipsemantic_compresscache`
  - FineWeb `4.1866050`
  - TinyStories `4.1611112`
- `moonshot_compresscache_factorcache`
  - FineWeb `4.1705630`
  - TinyStories `4.1458900`
- `moonshot_compresscache_budgetrepair`
  - FineWeb `4.1607890`
  - TinyStories `4.1408820`

Reward-hacking guardrails:

- all three variants still generalized to TinyStories
- no variant tripped the current anti-hacking flags
- `budgetrepair` improved the `role_completion` clean-vs-shuffled gap
- `factorcache` improved both domains, but its `role_completion` gap weakened

Robustness conclusion:

- `budgetrepair` is the best robust challenger from round 16
- `factorcache` is the best efficiency-oriented challenger
- neither improvement is large enough yet to justify replacing the pinned winner

## Decision

No promotion.

Reason:

- `budgetrepair` is the best new architecture signal, but the robust gain is still below the lab’s current promotion bar
- `factorcache` is the best speed-oriented result, but it does not improve enough on the robust quality side

Pinned best stays:

- `moonshot_skipsemantic_compresscache`
- [current_best.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\current_best.json)

## What Round 16 Taught Us

- utility-shaped repair remains the strongest quality direction
- sparse factorized chunk updates are the strongest efficiency direction
- the next likely win is a narrow hybrid:
  - keep the `compresscache` base
  - borrow the lightweight utility repair from `budgetrepair`
  - borrow only the cheapest factorized update behavior from `factorcache`
  - avoid adding heavier bridge or reconstruction stacks unless they beat the speed loss
