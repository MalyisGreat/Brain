# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris
- seeds: 0
- seq_len: 128
- max_updates: 2
- eval_interval: 1

## Ranking by Mean Test Loss

- gru: test_loss=4.7323, bpb=6.8273, ppl=113.56, loss_drop=0.7949, tokens/sec=8234.7
- rhm: test_loss=4.7905, bpb=6.9112, ppl=120.36, loss_drop=0.7643, tokens/sec=70.0
- polaris: test_loss=4.8144, bpb=6.9457, ppl=123.27, loss_drop=0.6897, tokens/sec=47.8
