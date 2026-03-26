# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris
- seeds: 0
- seq_len: 128
- max_updates: 100
- eval_interval: 20

## Ranking by Mean Test Loss

- gru: test_loss=1.8052, bpb=2.6044, ppl=6.08, loss_drop=3.7370, tokens/sec=165118.1
- rhm: test_loss=1.9076, bpb=2.7521, ppl=6.74, loss_drop=3.6714, tokens/sec=733.0
- polaris: test_loss=2.1164, bpb=3.0534, ppl=8.30, loss_drop=3.3760, tokens/sec=468.4
