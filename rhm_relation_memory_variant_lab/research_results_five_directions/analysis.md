# Five-Direction RHM Sweep

Primary KPI: quick FineWeb LM validation loss.

Current outcome:

- New LM quality champion: `research_sparse_admission`
- Best efficiency fallback remains: `surprise_role_gate_microcells_stride3_lazyentities`
- Strong secondary challenger: `research_deep_synthesis`

Directions tested:

1. `research_sparse_admission`
   Hypothesis: tighter sparse reads and cheaper memory admission improve language learning more than a larger relation world.
2. `research_delta_xgate_combo`
   Hypothesis: delta-style writes plus stronger memory gating improve transport depth.
3. `research_hierarchical_query`
   Hypothesis: hierarchical chunk summaries and slow chunk state improve multiscale depth.
4. `research_conditional_relation`
   Hypothesis: ordinary language should use a cheaper default path, only leaning on relation routing conditionally.
5. `research_deep_synthesis`
   Hypothesis: combine adaptive retention, chunk hierarchy, lighter sparse reads, and transport delta for a better quality model.

Sweep results from `summary.json`:

- `research_sparse_admission`: LM loss `3.2935`, async bind `0.6999`, role completion `0.6935`
- `research_deep_synthesis`: LM loss `3.2941`, async bind `0.7022`, role completion `0.6936`
- `research_hierarchical_query`: LM loss `3.3122`, async bind `0.6904`, role completion `0.7065`
- `research_adaptive_retention`: LM loss `3.3142`, async bind `0.6904`, role completion `0.7070`
- `research_delta_xgate_combo`: LM loss `3.3223`, async bind `0.6904`, role completion `0.7069`
- `research_conditional_relation`: LM loss `3.3399`, async bind `0.6899`, role completion `0.7128`

Finalist verification from `runtime_results_finalists_verify/summary.json`:

- `research_sparse_admission`: loss `3.5729`, acc `0.16138`, `968.65` tokens/sec
- `research_deep_synthesis`: loss `3.5812`, acc `0.16013`, `917.60` tokens/sec
- `research_conditional_relation`: loss `3.6210`, acc `0.15879`, `1151.49` tokens/sec
- `research_hierarchical_query`: loss `3.6786`, acc `0.16019`, `1011.20` tokens/sec
- `research_adaptive_retention`: loss `3.6830`, acc `0.16028`, `1025.30` tokens/sec
- `gru`: loss `3.8366`, acc `0.15843`, `75577.84` tokens/sec

Interpretation:

- `research_sparse_admission` is the best direct language learner in this round and the only direction with a clear >1% win over the previous RHM quality champion on the main KPI.
- `research_deep_synthesis` is real, but too slow to beat `research_sparse_admission`.
- `research_hierarchical_query` helped a little, but not enough to justify promotion.
- `research_conditional_relation` improved speed relative to the new quality leaders and sometimes helped accuracy, but it did not win on loss.
- `research_delta_xgate_combo` did not carry its complexity.

Main lesson:

RHM currently benefits more from stricter admission and smaller active memory than from broader relation machinery. The biggest remaining weakness is still runtime efficiency relative to standard recurrent baselines.
