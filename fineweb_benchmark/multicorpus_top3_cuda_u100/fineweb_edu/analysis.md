# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris
- seeds: 0
- seq_len: 128
- max_updates: 100
- eval_interval: 20

## Ranking by Mean Test Loss

- gru: test_loss=2.2113, bpb=3.1902, ppl=9.13, loss_drop=3.3194, tokens/sec=165326.1
- polaris: test_loss=2.4528, bpb=3.5386, ppl=11.62, loss_drop=3.0487, tokens/sec=469.3
- rhm: test_loss=2.6825, bpb=3.8700, ppl=14.62, loss_drop=2.8656, tokens/sec=737.3
