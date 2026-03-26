# Efficiency Priorities

## What the smoke benchmark already says

On the current early-learning smoke benchmark:

- `transformer` is the strongest raw compute baseline
- `gru` is also far ahead on throughput
- `rhm` and the pinned best RHM variant are only competitive on loss drop per seen token, not on loss drop per second

That means the next serious work should target the compute base first.

## Top 5 Designs To Implement First

### 1. `E01` retention_transport_rhm

Why first:

- directly targets the hot transport path
- most likely to improve runtime without removing the memory path

### 2. `E03` skip_compute_rhm

Why second:

- the lab already showed that chunk skipping can help
- this is the cleanest path to large efficiency gains if the skip signal improves

### 3. `E07` factorized_cache_plus_role_branch

Why third:

- factorized memory/cache already looked promising locally
- separate role branch may preserve structured behavior better than the current mixed path

### 4. `E06` utility_budgeted_memory

Why fourth:

- utility shaping is the most consistent local memory signal
- likely improves sample efficiency more than more gating

### 5. `E05` compressive_recent_detail

Why fifth:

- `compresscache` is the strongest current moonshot family
- this is the path that already has the best empirical footing in the lab

## Designs To Delay

- `E12` role_trace_query_memory
- `E15` proto_chunk_editor
- `E19` teacher_student_sparse_memory

These are still plausible, but they should wait until the compute-base problem is improved first.

