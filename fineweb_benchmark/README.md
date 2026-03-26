## FineWebEdu Benchmark

This folder holds a small natural-language benchmark derived from a locked
FineWebEdu sample.

Pipeline:

- `download_fineweb_sample.py`: stream and lock roughly 500k words of English
  FineWebEdu text.
- `fineweb_tasks.py`: derive grouped candidate-ranking tasks from the locked
  text sample.
- `run_fineweb_benchmark.py`: run all architectures on the compiled tasks and
  report grouped prompt-level metrics.

Compiled tasks:

- `next_sentence_fit_v1`
- `middle_sentence_fit_v1`
- `next_span_fit_v1`
- `masked_word_fit_v1`

The primary metric is grouped `Hit@1`, with `MRR` as the secondary ranking
metric. Plain binary accuracy is kept only as supporting information.
