# Handwritten Language Benchmark

## Overall

| Model | Group Hit@1 | Group MRR | Mean Acc | Mean Bal Acc | Mean F1 | Mean Runtime | Mean Total Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.3956 | 0.6401 | 0.7333 | 0.5000 | 0.0000 | 1.54 | 36409 |
| hybrid_rdn | 0.3460 | 0.5822 | 0.6668 | 0.4988 | 0.1013 | 33.87 | 37849 |
| polaris | 0.3409 | 0.5992 | 0.7333 | 0.5000 | 0.0000 | 31.46 | 45978 |
| rhm | 0.3341 | 0.5965 | 0.7267 | 0.5012 | 0.0124 | 18.25 | 61653 |
| cgwp | 0.3052 | 0.5642 | 0.6778 | 0.5117 | 0.0746 | 4.28 | 26179 |
| mosaic_pacer | 0.2671 | 0.5505 | 0.7333 | 0.5000 | 0.0000 | 99.85 | 69775 |
| prdbn | 0.2587 | 0.5417 | 0.6556 | 0.5000 | 0.0734 | 10.11 | 26109 |
| pacdr | 0.2548 | 0.5215 | 0.7048 | 0.5000 | 0.0159 | 9.01 | 25968 |

## Per-Task Winners

- `dialogue_response_fit_v1`: `polaris` (Hit@1=0.3667, MRR=0.6328, Acc=0.8000)
- `fact_claim_fit_v1`: `gru` (Hit@1=0.4167, MRR=0.6667, Acc=0.6667)
- `fact_qa_fit_v1`: `hybrid_rdn` (Hit@1=0.6250, MRR=0.7986, Acc=0.6111)
- `procedure_next_step_fit_v1`: `gru` (Hit@1=0.4167, MRR=0.6181, Acc=0.7500)
- `reasoning_answer_fit_v1`: `hybrid_rdn` (Hit@1=0.2667, MRR=0.4944, Acc=0.6833)
- `reference_resolution_fit_v1`: `gru` (Hit@1=0.4667, MRR=0.6611, Acc=0.7500)
- `story_continuation_fit_v1`: `rhm` (Hit@1=0.5556, MRR=0.7361, Acc=0.7500)
