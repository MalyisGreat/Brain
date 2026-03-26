## Language Benchmark

This folder holds a handwritten language-learning benchmark for the moonshot architectures.

It has two layers:

- `corpus/`: manually authored JSONL shards covering dialogue, factual writing, procedures, stories, and reasoning.
- `data/`: locked train/val/test task splits compiled from the corpus.

Compiled language tasks:

- `dialogue_response_fit_v1`
- `fact_claim_fit_v1`
- `fact_qa_fit_v1`
- `procedure_next_step_fit_v1`
- `story_continuation_fit_v1`
- `reasoning_answer_fit_v1`
- `reference_resolution_fit_v1`

The benchmark uses a shared train-only vocabulary, padded token-id sequences, shared context features, and the same text wrapper around every architecture.
