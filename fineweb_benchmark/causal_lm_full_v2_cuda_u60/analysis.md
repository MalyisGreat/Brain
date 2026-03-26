# FineWebEdu Byte Causal LM Benchmark

- models: gru, pacdr, cgwp, prdbn, hybrid_rdn, polaris, mosaic_pacer, rhm
- seeds: 0
- seq_len: 64
- max_updates: 60
- eval_interval: 10

## Ranking by Mean Test Loss

- gru: test_loss=2.5781, bpb=3.7194, ppl=13.17, loss_drop=3.0270, tokens/sec=145816.2
- rhm: test_loss=2.6593, bpb=3.8366, ppl=14.29, loss_drop=2.9032, tokens/sec=2799.0
- polaris: test_loss=2.7602, bpb=3.9821, ppl=15.80, loss_drop=2.8036, tokens/sec=1074.8
- hybrid_rdn: test_loss=2.7687, bpb=3.9944, ppl=15.94, loss_drop=2.8300, tokens/sec=973.3
- prdbn: test_loss=3.1126, bpb=4.4906, ppl=22.48, loss_drop=2.4428, tokens/sec=3048.6
- pacdr: test_loss=3.1484, bpb=4.5421, ppl=23.30, loss_drop=2.4511, tokens/sec=3183.5
- cgwp: test_loss=3.1645, bpb=4.5655, ppl=23.68, loss_drop=2.3891, tokens/sec=6533.6
- mosaic_pacer: test_loss=3.1663, bpb=4.5681, ppl=23.72, loss_drop=2.4902, tokens/sec=404.2
