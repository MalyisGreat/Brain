# Robustness Audit Round 1

Purpose:

- check whether current RHM wins survive multi-seed reruns
- check whether they generalize across a second text domain
- check whether native-task gains collapse under shuffled-label controls

Models audited:

- `moonshot_skipsemantic_compresscache`
- `moonshot_compresscache_preservebridge`
- `moonshot_compresscache_sparsecombo_reconstruct`

Artifacts:

- [summary.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\robustness_audit_round1\summary.json)

## Main Finding

The benchmark surface is safer now, and it does **not** support claiming a new winner.

Under multi-seed LM evaluation, the pinned base stayed best:

- `moonshot_skipsemantic_compresscache`
  - FineWeb mean loss `4.186605`
  - TinyStories mean loss `4.161111`
- `moonshot_compresscache_preservebridge`
  - FineWeb mean loss `4.190424`
  - TinyStories mean loss `4.161373`
- `moonshot_compresscache_sparsecombo_reconstruct`
  - FineWeb mean loss `4.192967`
  - TinyStories mean loss `4.163148`

So the recent single-seed challenger wins do **not** hold up as robust improvements.

## Reward-Hacking Check

The shuffled-label controls did not show obvious cheating:

- all models stayed close to chance on shuffled-label native tasks
- all models passed the simple anti-hacking flags in the audit summary

But the stronger warning is this:

- the clean vs shuffled accuracy gap on the native tasks is tiny
- `async_bind` gap was only about `0.0208`
- `role_completion` gap was only about `0.0052`

That means the current short-budget native probes are weak discriminators.

They are not reward-hacked in the narrow sense, but they are also not strong enough to serve as decisive evidence.

## What To Trust

Trust more:

- multi-seed FineWeb LM loss
- cross-domain LM loss
- consistency across seeds

Trust less:

- single-seed native-task wins
- tiny native-probe deltas at 2-3 epochs

## Practical Consequence

For now, the pinned winner should stay:

- `moonshot_skipsemantic_compresscache`

And promotion criteria should be treated as:

- no single-seed promotion
- require multi-seed FineWeb improvement
- require no regression on TinyStories
- treat current native probes as secondary until they are made harder
