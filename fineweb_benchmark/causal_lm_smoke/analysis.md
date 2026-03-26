# FineWebEdu Byte Causal LM Benchmark

- models: gru, pacdr
- seeds: 0
- seq_len: 64
- max_updates: 10
- eval_interval: 5

## Ranking by Mean Test Loss

- gru: test_loss=3.2337, bpb=4.6652, ppl=25.37, loss_drop=2.2615, tokens/sec=60879.3
- pacdr: test_loss=4.6372, bpb=6.6901, ppl=103.25, loss_drop=0.9622, tokens/sec=3568.7
