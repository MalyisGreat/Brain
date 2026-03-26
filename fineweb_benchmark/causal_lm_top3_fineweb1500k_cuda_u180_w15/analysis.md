# FineWebEdu 1.5M Direct-LM Benchmark

## Configuration

- Dataset: `HuggingFaceFW/fineweb-edu` `sample-10BT`
- Locked raw sample: `raw/finewebedu_sample-10BT_1500k.jsonl`
- Filters: English only, `language_score >= 0.95`, `min_doc_words >= 160`
- Training bytes: full train split from the 1.5M-word sample (`5,533,353` bytes)
- Validation/test bytes: `131,072` each
- Objective: byte-level causal next-token loss
- Sequence length: `128`
- Embedding dim: `96`
- Width scale: `1.5`
- Batch size: `16`
- Updates: `180`

## Models Run

- `gru`
- `rhm`
- `polaris`

`hybrid_rdn` was excluded from the long run after a width sweep showed it remained unstable and effectively inactive under this larger-language setup.

## Final Test Metrics

| model | params | test loss | bpb | ppl | token acc | tokens/sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 141,473 | 2.0343 | 2.9349 | 7.6472 | 0.4123 | 187,396 |
| rhm | 209,360 | 2.1793 | 3.1441 | 8.8405 | 0.3655 | 781 |
| polaris | 155,640 | 2.2599 | 3.2603 | 9.5818 | 0.3553 | 495 |

## Learning-Speed Readout

Validation loss by checkpoint:

| step | gru | rhm | polaris |
| ---: | ---: | ---: | ---: |
| 20 | 2.9000 | 2.7407 | 3.1440 |
| 40 | 2.5557 | 2.4811 | 2.8210 |
| 60 | 2.3958 | 2.3726 | 2.6426 |
| 80 | 2.2878 | 2.3166 | 2.5297 |
| 100 | 2.2171 | 2.2885 | 2.4560 |
| 120 | 2.1584 | 2.2653 | 2.3956 |
| 140 | 2.1110 | 2.2330 | 2.3436 |
| 160 | 2.0743 | 2.2144 | 2.3000 |
| 180 | 2.0383 | 2.1887 | 2.2566 |

Interpretation:

- `rhm` learns language structure faster than `gru` early. It has the best validation loss through roughly the first `60` updates.
- `gru` overtakes later and finishes clearly ahead.
- `polaris` is slower both to start and to finish, but it keeps improving smoothly and does not collapse.

## Dynamic-State Behavior

- `rhm` remained sparse-but-active under text:
  - `event_rate` rose from about `0.30` at step `20` to about `0.40` at step `180`
  - `active_fraction` stayed around `0.22` to `0.29`
- `polaris` stayed denser:
  - `event_rate` around `0.43` to `0.49`
  - `active_fraction` around `0.55` to `0.63`, ending near `0.55`
- `gru` is fully dense by construction.

This suggests `rhm` is currently the cleanest "structured sparse learner" among the moonshots, while `polaris` is still paying a higher activity cost.

## Width-Sweep Decision

The short width sweep used the same 1.5M-word sample and tested `width_scale` values `1.0`, `1.25`, and `1.5`.

Main findings:

- `gru` improved monotonically with width.
- `rhm` improved monotonically with width.
- `polaris` improved in loss with width, though token accuracy stayed noisy early.
- `hybrid_rdn` remained badly under-active at all widths and was not competitive enough to justify the long run.

## Bottom Line

- Best final language learner: `gru`
- Best moonshot: `rhm`
- Best early learner among the top three: `rhm`
- Most plausible next architecture to scale further: `rhm`
- `polaris` is viable but currently slower and less efficient than `rhm`
