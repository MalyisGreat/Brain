# Lane Sweep Round 5

Primary KPI: quick FineWeb validation loss on the shared 8-update CUDA runtime benchmark.

Current champion:
- `research_sparse_assoclite`
- best val loss: `3.2993077971`
- final token accuracy: `0.1594720378`
- runtime: `72.3638s`

Candidates:

1. `research_sparse_assoclite_skiplight`
- hypothesis: mild chunk skipping can trim runtime without changing the core behavior
- best val loss: `3.2993077971`
- final token accuracy: `0.1594720378`
- runtime: `72.4871s`
- result: no language gain, runtime neutral to slightly worse in the combined sweep

2. `research_sparse_assoclite_relsharp`
- hypothesis: slightly sharper reads and relation gating can improve memory selectivity
- best val loss: `3.2992644008`
- final token accuracy: `0.1594567788`
- runtime: `71.7910s`
- result: essentially tied with the champion; too small to matter

3. `research_sparse_assoclite_chunkresid`
- hypothesis: slower chunk memory updates plus chunk-summary residual support can preserve language quality while improving efficiency
- best val loss: `3.2949720549`
- final token accuracy: `0.1611810483`
- runtime: `62.5528s`
- result: strongest efficiency candidate; reproducible but only ~0.13% better loss than champion

4. `research_sparse_assoclite_assocfallback`
- hypothesis: reduce explicit relation dependence and lean harder on the associative trace
- best val loss: `3.3359934903`
- final token accuracy: `0.1587853819`
- runtime: `72.4534s`
- result: rejected

5. `research_sparse_assoclite_condskip`
- hypothesis: combine conditional relation use with mild chunk skipping
- best val loss: `3.2762410634`
- final token accuracy: `0.1638513771`
- runtime: `72.4377s`
- result: best raw language-loss candidate, reproducible, but only ~0.70% better loss than champion

Verification rerun:
- `research_sparse_assoclite`: `3.2993077971`
- `research_sparse_assoclite_chunkresid`: `3.2949720549`
- `research_sparse_assoclite_condskip`: `3.2762410634`

Native probes:
- `async_bind` best val loss:
  - `research_sparse_assoclite`: `0.7005697489`
  - `research_sparse_assoclite_chunkresid`: `0.7019013365`
  - `research_sparse_assoclite_condskip`: `0.7010218104`
- `role_completion` best val loss:
  - `research_sparse_assoclite`: `0.6935463945`
  - `research_sparse_assoclite_chunkresid`: `0.6944028139`
  - `research_sparse_assoclite_condskip`: `0.6938527425`

Decision:
- keep `research_sparse_assoclite` pinned as current best
- keep `research_sparse_assoclite_chunkresid` as the best efficiency-side challenger
- keep `research_sparse_assoclite_condskip` as the best language-loss challenger
- do not promote any new champion yet because no candidate cleared a >=1.0% relative improvement on the primary KPI
