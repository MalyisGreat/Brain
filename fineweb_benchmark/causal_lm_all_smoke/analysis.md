# FineWebEdu Byte Causal LM Benchmark

- models: gru, pacdr, cgwp, prdbn, hybrid_rdn, polaris, mosaic_pacer, rhm
- seeds: 0
- seq_len: 64
- max_updates: 2
- eval_interval: 1

## Ranking by Mean Test Loss

- polaris: test_loss=5.1147, bpb=7.3790, ppl=166.45, loss_drop=0.4481, tokens/sec=442.2
- gru: test_loss=5.1812, bpb=7.4748, ppl=177.89, loss_drop=0.4055, tokens/sec=8485.7
- rhm: test_loss=5.1890, bpb=7.4862, ppl=179.30, loss_drop=0.3586, tokens/sec=1099.7
- mosaic_pacer: test_loss=5.2444, bpb=7.5661, ppl=189.50, loss_drop=0.4199, tokens/sec=166.4
- prdbn: test_loss=5.3580, bpb=7.7299, ppl=212.29, loss_drop=0.2155, tokens/sec=1244.4
- cgwp: test_loss=5.4253, bpb=7.8271, ppl=227.09, loss_drop=0.1375, tokens/sec=2716.2
- hybrid_rdn: test_loss=5.4375, bpb=7.8447, ppl=229.87, loss_drop=0.1558, tokens/sec=408.2
- pacdr: test_loss=5.4666, bpb=7.8866, ppl=236.64, loss_drop=0.1512, tokens/sec=1208.8
