# FineWebEdu Benchmark

## Overall

| Model | Group Hit@1 | Group MRR | Mean Acc | Mean Bal Acc | Mean F1 | Mean Runtime | Mean Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.3591 | 0.5966 | 0.7625 | 0.5000 | 0.0000 | 5.28 | 208057 |
| pacdr | 0.3117 | 0.5607 | 0.7625 | 0.5000 | 0.0000 | 23.80 | 197856 |
| prdbn | 0.2895 | 0.5449 | 0.7625 | 0.5000 | 0.0000 | 26.58 | 197997 |
| cgwp | 0.2664 | 0.5366 | 0.7625 | 0.5000 | 0.0000 | 11.92 | 198003 |
| hybrid_rdn | 0.2618 | 0.5276 | 0.5308 | 0.4916 | 0.2184 | 90.61 | 208345 |
| polaris | 0.2529 | 0.5257 | 0.7625 | 0.5000 | 0.0000 | 84.46 | 216410 |
| mosaic_pacer | 0.2507 | 0.5244 | 0.7625 | 0.5000 | 0.0000 | 259.99 | 240319 |
| rhm | 0.2380 | 0.5186 | 0.7625 | 0.5000 | 0.0000 | 51.34 | 233301 |

## Per-Task Winners

- `masked_word_fit_v1`: `gru` (Hit@1=0.7451, MRR=0.8418, Acc=0.8000)
- `middle_sentence_fit_v1`: `pacdr` (Hit@1=0.2727, MRR=0.5522, Acc=0.7500)
- `next_sentence_fit_v1`: `pacdr` (Hit@1=0.2828, MRR=0.5387, Acc=0.7500)
- `next_span_fit_v1`: `prdbn` (Hit@1=0.2903, MRR=0.5385, Acc=0.7500)
