# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris
- seeds: 0
- seq_len: 128
- max_updates: 100
- eval_interval: 20

## Ranking by Mean Test Loss

- gru: test_loss=2.1725, bpb=3.1342, ppl=8.78, loss_drop=3.3522, tokens/sec=165845.5
- rhm: test_loss=2.2409, bpb=3.2329, ppl=9.40, loss_drop=3.3246, tokens/sec=737.0
- polaris: test_loss=2.3856, bpb=3.4417, ppl=10.87, loss_drop=3.1128, tokens/sec=468.3
