# Compute Base Round 1

Primary objective: find the fastest compute base for the current RHM family without giving back short-run FineWeb language learning.

## Stage 1

Ten compute ideas were screened against the current champion `research_sparse_assoclite`:

1. `research_sparse_assoclite_skiplight`
2. `research_sparse_assoclite_relsharp`
3. `research_sparse_assoclite_chunkresid`
4. `research_sparse_assoclite_assocfallback`
5. `research_sparse_assoclite_condskip`
6. `compute_fusedpair_assoclite`
7. `compute_lowrankrole_assoclite`
8. `compute_celllite_condskip`
9. `compute_entitylite_chunkresid`
10. `compute_combo_fastbase`

Questions and idea definitions are stored in `questions_and_ideas.json`.

Stage-1 screen outputs are stored per idea under `stage1/`.

Shortlisted for stage 2:

- `research_sparse_assoclite_assocfallback`
- `compute_celllite_condskip`
- `compute_fusedpair_assoclite`
- `research_sparse_assoclite_relsharp`
- `compute_combo_fastbase`
- `research_sparse_assoclite_chunkresid`

## Stage 2

Longer rerun outputs are stored per model under `stage2/`.

Key results:

- `compute_celllite_condskip`: `3.1969` val loss, `63.62s`
- `research_sparse_assoclite_assocfallback`: `3.1659`, `74.61s`
- `compute_combo_fastbase`: `3.3093`, `64.54s`
- `compute_fusedpair_assoclite`: `3.3110`, `74.04s`
- `research_sparse_assoclite_chunkresid`: `3.3227`, `64.40s`
- `research_sparse_assoclite`: `3.3255`, `74.84s`

Interpretation:

- `assocfallback` had the best raw LM loss but degraded the relational probes too much.
- `compute_celllite_condskip` gave the best overall compute-base tradeoff.
- `compute_combo_fastbase` was a respectable secondary option, but not as strong as `compute_celllite_condskip`.

## Stage 3

Seed-1 verification is in `stage3_verify_seed1.json`.

Verification ranking:

- `compute_celllite_condskip`: `3.3504`, `43.46s`
- `compute_combo_fastbase`: `3.3522`, `44.31s`
- `research_sparse_assoclite_assocfallback`: `3.3591`, `51.01s`
- `research_sparse_assoclite`: `3.3829`, `50.87s`

## Decision

`compute_celllite_condskip` is the new compute-base champion.

Why it was promoted:

- lower FineWeb validation loss than the prior champion
- materially faster runtime than the prior champion
- held up again on the seed-1 verification run

Why it is not a universal champion claim:

- native relational probes regressed slightly
- this promotion is specifically for the compute-base objective

The live champion record was updated in `current_best.json`, and the prior record was preserved in `current_best_pre_compute_round1_20260325.json`.
