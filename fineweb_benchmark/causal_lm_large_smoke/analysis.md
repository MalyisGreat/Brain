# FineWebEdu Byte Causal LM Benchmark

- models: gru, rhm, polaris, hybrid_rdn
- seeds: 0
- seq_len: 128
- max_updates: 2
- eval_interval: 1

## Ranking by Mean Test Loss

- gru: test_loss=4.7284, bpb=6.8216, ppl=113.11, loss_drop=0.7703, tokens/sec=13506.3
- rhm: test_loss=4.7723, bpb=6.8850, ppl=118.19, loss_drop=0.7655, tokens/sec=387.1
- polaris: test_loss=4.7960, bpb=6.9192, ppl=121.03, loss_drop=0.6826, tokens/sec=262.2
- hybrid_rdn: test_loss=5.5457, bpb=8.0008, ppl=256.14, loss_drop=0.0066, tokens/sec=668.5
