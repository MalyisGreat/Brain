# Cross-Benchmark Analysis

## Benchmark Layers

The current project has four distinct benchmark layers, and they answer different questions:

1. `benchmark_suite/full_run_v2_cpu_e3_s012`
   - Mechanism-heavy synthetic tasks.
   - Best overall: `rhm`.
   - Best small efficient moonshot: `prdbn`.

2. `language_benchmark/full_v2_grouped_cpu_e8_s012`
   - Handwritten language-style ranking tasks.
   - Best overall: `gru`.
   - Best moonshots: `hybrid_rdn`, `polaris`, `rhm`.

3. `fineweb_benchmark/full_v2_fixed_cpu_e4_s012`
   - FineWebEdu ranking/coherence tasks, not direct next-token learning.
   - Best overall: `gru`.
   - Coherence-only ranking favored `pacdr` and `prdbn`.

4. `fineweb_benchmark/causal_lm_full_v2_cuda_u60`
   - Direct byte-level next-token learning with fixed update budget.
   - Best overall: `gru`.
   - Best moonshot: `rhm`.

These layers disagree on purpose. A model can be good at coherence discrimination and still be weak at actual language-model loss.

## What Generalizes

### 1. Explicit structure helps when the task really is structured

`rhm` is the most consistent moonshot across mechanism tasks and direct language loss.

- Mechanism suite mean test accuracy: `0.5906`
- Direct causal LM test loss: `2.6593`
- It is the only moonshot that stays near the GRU on direct held-out language loss.

Interpretation:
- Writable relation-style state is not just synthetic-task overfitting.
- The current RHM front-end is crude, but the memory object itself seems useful.

### 2. Pure coherence wins do not automatically transfer to language learning

`pacdr` and `prdbn` looked strong on FineWeb coherence ranking, but they fell back on direct byte-level LM.

- `pacdr` coherence-only ranking was strong.
- Direct LM event rate collapsed to about `0.003`.
- `prdbn` direct LM event rate saturated to about `0.986`.

Interpretation:
- These two are finding temporal/coherence signals.
- Their gating is badly calibrated for dense language streams.
- They are currently specialists, not general learners.

### 3. Analog transport matters

`hybrid_rdn` and `polaris` both improved strongly between 30 and 60 updates on direct LM:

- `hybrid_rdn`: val loss `3.0421 -> 2.7611`
- `polaris`: val loss `3.0553 -> 2.7619`

Interpretation:
- Their smoother analog state paths are doing real work.
- They are slower than GRU and RHM, but they are not dead ends.
- They look like medium-potential architectures with expensive implementations.

### 4. Dense routing is expensive unless it earns its keep

`mosaic_pacer` is the clearest warning sign.

- Direct LM test loss: `3.1663`
- Runtime: about `304s` for the fixed 60-update run
- Very small gain from step 30 to 60

Interpretation:
- The current lobe/workspace/router stack is too costly.
- The coherence/workspace idea may still be valid, but the present implementation is not competitive.

## Direct Language-Learning Ranking

From `causal_lm_full_v2_cuda_u60/summary.json`:

1. `gru`:
   - test loss `2.5781`
   - bpb `3.7194`
   - token accuracy `0.2811`
   - fastest by a huge margin

2. `rhm`:
   - test loss `2.6593`
   - bpb `3.8366`
   - token accuracy `0.2451`
   - strongest moonshot

3. `polaris`:
   - test loss `2.7602`
   - bpb `3.9821`

4. `hybrid_rdn`:
   - test loss `2.7687`
   - bpb `3.9944`

5. `prdbn`:
   - test loss `3.1126`

6. `pacdr`:
   - test loss `3.1484`

7. `cgwp`:
   - test loss `3.1645`

8. `mosaic_pacer`:
   - test loss `3.1663`

## Learning-Speed Ranking

At 10 updates:

1. `gru`
2. `rhm`
3. `polaris`
4. `mosaic_pacer`

At 20 updates:

1. `rhm`
2. `gru`
3. `polaris`
4. `mosaic_pacer`

At 30 updates:

1. `rhm`
2. `gru`
3. `hybrid_rdn`
4. `polaris`

At 60 updates:

1. `gru`
2. `rhm`
3. `polaris`
4. `hybrid_rdn`

Interpretation:
- `rhm` is the fastest-learning moonshot early and mid-training.
- `gru` eventually overtakes it and remains vastly faster wall-clock.
- `hybrid_rdn` and `polaris` are slow starters but continue improving.
- `mosaic_pacer` starts reasonably but plateaus quickly.

## Calibration Problems By Architecture

### PACDR

- event rate nearly zero in direct LM
- active fraction zero

Likely issue:
- phase gate is too hard or too decoupled from dense language input
- the model is suppressing almost all evidence instead of routing it

### PRDBN

- burst gate almost always on
- active fraction almost one

Likely issue:
- the burst path is no longer selective
- tonic and burst channels have effectively collapsed into a dense model

### CGWP

- active fraction about `0.96`
- test loss still weak

Likely issue:
- the windowed event is not really windowed under byte-level text
- branch state is acting like a broad detector instead of a Goldilocks gate

### Hybrid RDN

- strong moonshot result
- expensive runtime

Likely issue:
- current branch count / hidden size / readout are too heavy for the gain

### Polaris

- almost tied with Hybrid RDN
- still improving with more updates

Likely issue:
- lobe/router machinery is promising, but current implementation cost is high

### Mosaic PACER

- weak final loss
- worst runtime
- almost no late gain

Likely issue:
- too much machinery between token and useful state update
- coherence/workspace path is overbuilt for the current data scale

### RHM

- best moonshot
- still slower than GRU

Likely issue:
- front-end token handling is not strong enough yet
- the memory core is stronger than the current writer/reader interface

## What The Synthesis Model Should Probably Borrow

From the current evidence, the best ingredients are:

- GRU:
  - simple dense transport
  - fast token-to-token credit flow

- RHM:
  - explicit writable structured memory
  - strongest moonshot direct language result

- Hybrid RDN:
  - analog resonant transport without catastrophic sparsity

- Polaris:
  - multi-timescale lobe structure that continues improving with more updates

The weakest ingredients to copy directly are:

- PACDR hard phase gating in its current form
- PRDBN burst gate in its current saturated form
- full MOSAIC workspace/router stack in its current cost profile

## Immediate Research Direction

The current best next bets are:

1. Improve `rhm` first.
   - It already wins the moonshot field on direct LM.
   - Better token front-end and cheaper write/read should be highest ROI.

2. Keep `polaris` and `hybrid_rdn` alive.
   - They are the strongest non-memory alternatives.
   - They need efficiency work, not abandonment.

3. Recalibrate `pacdr`, `prdbn`, and `cgwp`.
   - They are not useless.
   - They need activation-range fixes before any fair language judgment.

4. Use synthesis to merge:
   - dense transport
   - explicit writable memory
   - softer resonant modulation

That combination is the most justified by the data so far.
