# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris
- seeds: 0
- seq_len: 128
- max_updates: 100
- eval_interval: 20

## Ranking by Mean Test Loss

- gru: test_loss=2.2081, bpb=3.1857, ppl=9.10, loss_drop=3.3487, tokens/sec=165869.8
- rhm: test_loss=2.2990, bpb=3.3168, ppl=9.96, loss_drop=3.2816, tokens/sec=730.6
- polaris: test_loss=2.4709, bpb=3.5647, ppl=11.83, loss_drop=3.0671, tokens/sec=465.7
