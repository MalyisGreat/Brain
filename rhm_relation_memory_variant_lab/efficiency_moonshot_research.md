# Efficiency Moonshot Research Brief

## Objective

Find architecture directions that could plausibly improve this RHM family by a large margin on:

- sample efficiency
- compute efficiency
- hardware-efficiency proxy
- retained structured-memory behavior

This brief is intentionally biased toward mechanisms that can change the compute curve, not just shave tiny validation-loss deltas.

## Current Position

From the existing local runs, the current RHM family is not competitive with standard small recurrent baselines on final language quality or throughput over noisy web text. The clearest existing local reference is the longer FineWeb causal-LM run in the benchmark suite:

- `gru`: better final loss and orders-of-magnitude faster tokens/sec
- `rhm`: better than some local moonshots, but still slower and weaker overall

The pinned RHM variant in this lab remains useful because it preserves sparse dynamic memory behavior and has been locally competitive on short-horizon and cleaner-domain runs. But the current loop is over-optimized for tiny short-benchmark wins.

## Research Directions That Actually Matter

### 1. Linear / retention sequence backbones

The strongest practical message from recent efficient-sequence work is simple: if the transport path stays quadratic or branch-heavy in the hot loop, the memory innovation does not matter enough. Retention- or state-space-style transport can keep long-context recurrence cheap enough that the memory path has a chance to matter.

Implication for this project:

- do not treat the current transport path as fixed
- make the RHM memory path a sparse side system over a cheaper main recurrence

Primary references:

- RetNet: [Retentive Network](https://arxiv.org/abs/2307.08621)
- Mamba-style selective state spaces: [Mamba](https://arxiv.org/abs/2312.00752)

### 2. Adaptive computation / selective updates

Skip-style or multiscale recurrence is still one of the cleanest ways to get orders-of-magnitude efficiency if it works. The local experiments already showed that chunking and skipped memory work can reduce runtime without fully destroying performance.

Implication:

- push computation skipping deeper into the architecture
- cheap path every token, expensive path only when surprise / uncertainty / role-need is high

Primary references:

- Skip RNN: [Skip RNN](https://arxiv.org/abs/1708.06834)
- HM-RNN: [Hierarchical Multiscale RNN](https://arxiv.org/abs/1609.01704)

### 3. Compressive memory instead of persistent full-detail memory

The local `compresscache` family is the strongest moonshot signal so far. That lines up with the broader idea from compressive memory: keep recent detail, compress older content, and avoid paying the same price for all history.

Implication:

- the best current path is not “more cells”
- it is “smarter cheap summaries plus selective detailed edits”

Primary reference:

- [Compressive Transformers](https://arxiv.org/abs/1911.05507)

### 4. Utility-shaped memory

Several local rounds show that utility-style weighting is one of the few ideas that repeatedly improves language metrics. This fits the broader lesson from retrieval memory: memory should be budgeted around future usefulness, not only surprise or recency.

Implication:

- track usefulness explicitly
- make write, keep, compress, and re-read decisions depend on utility estimates

Primary references:

- [Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Titans](https://arxiv.org/abs/2501.00663)

### 5. Fast associative side memory

Dense transport plus small associative side traces can improve early sample efficiency. Local `assoclite`-type wins were small but directionally real. The right question is not whether associative memory helps in isolation; it is whether it can cheaply help the main recurrence learn faster.

Implication:

- test small low-rank or key-value associative traces attached to a cheap transport base
- do not let them become the whole architecture

Primary reference:

- [Associative LSTM](https://proceedings.mlr.press/v48/danihelka16.html)

### 6. Explicit role / relation memory must earn its keep

Many later local variants improved language loss but collapsed the clean-vs-shuffled role gap. That means the current role probes are too weak, and some variants are improving the language metric while no longer using structured role behavior in a meaningful way.

Implication:

- no candidate should be treated as a true structured-memory win unless it preserves role-sensitive behavior on a stronger probe
- stronger relational probes are mandatory for honest promotion

### 7. Factorization is promising for efficiency

The strongest later challenger family was the `factorutility` line: factorized memory/cache mechanisms improved loss and speed together, but weakened role behavior. That suggests factorization is a real compute win, but it needs a better explicit role path.

Implication:

- factorize the generic memory path
- keep a narrow, explicit role branch instead of mixing both into one broad memory tensor

## Working Conclusions

The highest-leverage efficiency directions are:

1. cheaper transport backbone
2. deeper adaptive compute / skipping
3. compressive memory with utility-aware budgeting
4. factorized memory/cache
5. a narrow explicit role branch rather than broad role modulation everywhere

The lowest-leverage directions so far are:

- stacking more gates onto the same loop
- adding deeper persistent trace stacks without improving memory content
- promoting tiny single-seed wins without robust cross-domain or role-sensitive checks

## Required Evaluation Shift

The benchmark should optimize for:

- loss drop per second
- loss drop per seen token
- loss drop per parameter-second proxy
- cross-domain stability
- structured-memory retention

The benchmark should not optimize only for:

- best single-seed validation loss
- tiny short-run deltas without throughput accounting

