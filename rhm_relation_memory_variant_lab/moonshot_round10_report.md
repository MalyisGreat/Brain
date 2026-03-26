# Moonshot Round 10

## Goal

Try a more structural family on top of `moonshot_relboost_skipsemantic`: compressed trace memory, cache-style recent-read memory, stability memory, and overwrite protection.

## Variants

- `moonshot_skipsemantic_compress`
- `moonshot_skipsemantic_cache`
- `moonshot_skipsemantic_stability`
- `moonshot_skipsemantic_compresscache`
- `moonshot_skipsemantic_overwriteguard`

## Ideas

- Compressed trace:
  Keep a slow compressed hidden memory of chunk summaries and memory candidates.
- Cache trace:
  Keep a lightweight recent-read cache and reuse it in later query formation.
- Stability trace:
  Preserve low-novelty memory content as a long-lived stabilizer.
- Compress+cache:
  Combine compressed old context with a lightweight recent-read cache.
- Overwrite guard:
  Suppress overwriting memory when the candidate is too similar to existing content.

## Research Sweep

Artifacts:

- `moonshot_round10_research/summary.json`

Best sweep candidate:

- `moonshot_skipsemantic_compresscache`

Sweep comparison vs current winner:

- LM loss `3.2915300 -> 3.2879165`
- token accuracy `0.1603265 -> 0.1605707`
- runtime `64.61s -> 66.42s`
- async bind `0.6903479 -> 0.6901885`
- role completion `0.7055214 -> 0.7061277`

Interpretation:

- Compressed trace plus cache was the strongest new direction.
- Plain cache alone was the cleanest simple challenger.
- Stability helped a little but not enough to matter.
- Overwrite guarding did not pay for itself.

## Harder Verification

Artifacts:

- `moonshot_round10_verify_lm/summary.json`
- `moonshot_round10_verify_native.json`

LM verification at 10 updates:

- `moonshot_relboost_skipsemantic`
  - loss `3.1484316`
  - token accuracy `0.1862211`
  - runtime `66.97s`
- `moonshot_skipsemantic_cache`
  - loss `3.1468742`
  - token accuracy `0.1857328`
  - runtime `66.05s`
- `moonshot_skipsemantic_compresscache`
  - loss `3.1457244`
  - token accuracy `0.1862821`
  - runtime `66.46s`

Native verification:

- `async_bind`
  - current winner `0.6903479`
  - cache `0.6901569`
  - compresscache `0.6901885`
- `role_completion`
  - current winner `0.7055214`
  - cache `0.7061352`
  - compresscache `0.7061277`

## Decision

Promote `moonshot_skipsemantic_compresscache` as the new experimental overall best.

Reason:

- It beat the previous winner on the harder LM rerun in all three direct LM metrics:
  - lower loss
  - slightly higher token accuracy
  - slightly faster runtime
- It also slightly improved `async_bind`.
- It slightly regressed `role_completion`, but not enough to outweigh the broader gains.

## Takeaway

The strongest new signal is that the architecture benefits from **both** a compressed long-range hidden trace and a lightweight recent-read cache. That is a more structural memory improvement than the earlier trace-only rounds, and it looks like the best moonshot direction in this family right now.
