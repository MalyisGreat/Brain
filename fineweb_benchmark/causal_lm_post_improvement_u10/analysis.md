# FineWebEdu Byte Causal LM Benchmark

- models: gru, pacdr, cgwp, prdbn, hybrid_rdn, polaris, mosaic_pacer, rhm
- seeds: 0
- seq_len: 64
- max_updates: 10
- eval_interval: 5

## Ranking by Mean Test Loss

- rhm: test_loss=3.1303, bpb=4.5161, ppl=22.88, loss_drop=2.3809, tokens/sec=2014.4
- gru: test_loss=3.2156, bpb=4.6392, ppl=24.92, loss_drop=2.2921, tokens/sec=72087.0
- polaris: test_loss=3.3706, bpb=4.8627, ppl=29.09, loss_drop=2.1212, tokens/sec=1617.1
- mosaic_pacer: test_loss=3.3757, bpb=4.8701, ppl=29.24, loss_drop=2.1478, tokens/sec=616.5
- prdbn: test_loss=4.3303, bpb=6.2473, ppl=75.97, loss_drop=1.2425, tokens/sec=3354.9
- pacdr: test_loss=4.6720, bpb=6.7403, ppl=106.92, loss_drop=0.9285, tokens/sec=3402.3
- cgwp: test_loss=4.7560, bpb=6.8615, ppl=116.28, loss_drop=0.8193, tokens/sec=6256.6
- hybrid_rdn: test_loss=4.9029, bpb=7.0734, ppl=134.68, loss_drop=0.6660, tokens/sec=3502.2
