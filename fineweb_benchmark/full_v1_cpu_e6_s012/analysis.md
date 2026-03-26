# FineWebEdu Benchmark

## Overall

| Model | Group Hit@1 | Group MRR | Mean Acc | Mean Bal Acc | Mean F1 | Mean Runtime | Mean Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.4031 | 0.6195 | 0.7625 | 0.5000 | 0.0000 | 3.68 | 203641 |
| hybrid_rdn | 0.3990 | 0.6179 | 0.6193 | 0.4991 | 0.1554 | 68.94 | 203929 |
| pacdr | 0.3622 | 0.5920 | 0.4625 | 0.5000 | 0.2278 | 18.12 | 193440 |
| mosaic_pacer | 0.3250 | 0.5703 | 0.7625 | 0.5000 | 0.0000 | 200.55 | 235903 |
| prdbn | 0.3142 | 0.5621 | 0.6375 | 0.5000 | 0.1000 | 20.25 | 193581 |
| polaris | 0.3049 | 0.5677 | 0.7625 | 0.5000 | 0.0000 | 63.44 | 211994 |
| rhm | 0.3000 | 0.5536 | 0.7625 | 0.5000 | 0.0000 | 38.44 | 228885 |
| cgwp | 0.2990 | 0.5609 | 0.7208 | 0.5000 | 0.0333 | 9.03 | 193587 |

## Per-Task Winners

- `masked_word_fit_v1`: `gru` (Hit@1=0.8542, MRR=0.9156, Acc=0.8000)
- `middle_sentence_fit_v1`: `rhm` (Hit@1=0.2444, MRR=0.5241, Acc=0.7500)
- `next_sentence_fit_v1`: `gru` (Hit@1=0.3333, MRR=0.5611, Acc=0.7500)
- `next_span_fit_v1`: `hybrid_rdn` (Hit@1=0.3333, MRR=0.5712, Acc=0.7396)
