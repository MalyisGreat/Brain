# FineWebEdu Byte Causal LM Benchmark

- models: gru, pacdr, cgwp, prdbn, hybrid_rdn, polaris, mosaic_pacer, rhm
- seeds: 0
- seq_len: 64
- max_updates: 30
- eval_interval: 10

## Ranking by Mean Test Loss

- rhm: test_loss=2.8276, bpb=4.0794, ppl=16.91, loss_drop=2.7237, tokens/sec=2586.5
- gru: test_loss=2.9027, bpb=4.1877, ppl=18.22, loss_drop=2.6934, tokens/sec=112580.5
- hybrid_rdn: test_loss=3.0303, bpb=4.3718, ppl=20.70, loss_drop=2.5490, tokens/sec=932.0
- polaris: test_loss=3.0336, bpb=4.3766, ppl=20.77, loss_drop=2.5102, tokens/sec=1028.7
- mosaic_pacer: test_loss=3.1732, bpb=4.5780, ppl=23.88, loss_drop=2.4798, tokens/sec=386.0
- prdbn: test_loss=3.2074, bpb=4.6273, ppl=24.71, loss_drop=2.3389, tokens/sec=2880.6
- pacdr: test_loss=3.2284, bpb=4.6576, ppl=25.24, loss_drop=2.3627, tokens/sec=3095.7
- cgwp: test_loss=3.2585, bpb=4.7011, ppl=26.01, loss_drop=2.2922, tokens/sec=6373.7
