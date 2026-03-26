**RHM Research Directions**

Current baseline before this round:
- `surprise_role_gate_microcells_stride3_lazyentities`

Five directions tested:
- `research_act_halting`
  - Hypothesis: borrow soft adaptive-computation / skip-update behavior so boring chunks write less aggressively.
  - Inspiration: Skip RNN and Adaptive Computation Time.
- `research_retentive_chunk`
  - Hypothesis: replace flat chunk averaging with a decayed chunk summary so the end of each chunk dominates the memory write.
  - Inspiration: chunkwise recurrent retention.
- `research_fast_assoc`
  - Hypothesis: add a lightweight fast associative trace so recent relation-role structure can be reused cheaply.
  - Inspiration: associative memory / fast weights.
- `research_hopfield_refine`
  - Hypothesis: do one extra read refinement step to sharpen the memory attractor before writing or decoding.
  - Inspiration: modern Hopfield retrieval.
- `research_multiscale_slow`
  - Hypothesis: maintain a slow chunk state that conditions the faster transport path.
  - Inspiration: hierarchical multiscale recurrence.

Round-1 result:
- Best overall score: `research_act_halting`
- Best LM loss among single-direction variants: `research_act_halting`
- Best native-task support among single-direction variants: `research_fast_assoc` and `research_retentive_chunk` were slightly better than baseline on one native task each, but not enough to become the new champion.

Takeaways:
- The architecture is already close to a local optimum under the quick benchmark.
- Adaptive halting helps slightly by reducing unnecessary chunk writes.
- Fast associative traces also help slightly, but mainly as a secondary effect.
- Hopfield-style refinement costs too much runtime for the gain it delivered here.
- A slow multiscale state increased activity density without improving loss enough.

Follow-up synthesis:
- `research_combo_halting_assoc` combined the two best signals from this round.
- It produced the best quick FineWeb loss so far, but only by a tiny margin and at slightly worse runtime than the previous efficiency champion.
