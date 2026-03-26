**Round 2 Research Sweep**

Five separate directions were tested against the previous champion `research_combo_halting_assoc`:
- `research_delta_write`
- `research_xgate_memory`
- `research_adaptive_retention`
- `research_query_residual`
- `research_delta_xgate_combo`

Winner:
- `research_adaptive_retention`

Why it won:
- Best quick FineWeb LM loss in the 8-update sweep.
- Verified again in a second 6-update runtime benchmark.
- Slightly higher token accuracy than the previous champion in both runs.

Tradeoff:
- It is still slightly slower than the previous combo champion and slower than the older lazy-entity efficiency fallback.
- Native-task losses regressed slightly, so this is a quality-first promotion, not an across-the-board win.

Verification artifacts:
- `research_results_round2/summary.json`
- `runtime_results_round2_verify/summary.json`
