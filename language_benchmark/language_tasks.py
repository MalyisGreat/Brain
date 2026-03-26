from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+|[.,!?;:()/\\-]")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
MAX_VOCAB_SIZE = 512
MAX_SEQ_LEN = 160
CROSS_NEGATIVE_PER_POS = {
    "dialogue_response_fit_v1": 1,
    "fact_claim_fit_v1": 1,
    "fact_qa_fit_v1": 1,
    "procedure_next_step_fit_v1": 1,
    "story_continuation_fit_v1": 2,
    "reasoning_answer_fit_v1": 2,
    "reference_resolution_fit_v1": 2,
}

REQUIRED_SHARDS = (
    "dialogues.jsonl",
    "facts.jsonl",
    "procedures.jsonl",
    "stories.jsonl",
    "reasoning.jsonl",
)


@dataclass(frozen=True)
class LanguageTaskSpec:
    name: str
    description: str
    genre: str


TASK_SPECS: "OrderedDict[str, LanguageTaskSpec]" = OrderedDict(
    (
        ("dialogue_response_fit_v1", LanguageTaskSpec("dialogue_response_fit_v1", "Choose the coherent next response in a dialogue.", "dialogue")),
        ("fact_claim_fit_v1", LanguageTaskSpec("fact_claim_fit_v1", "Decide whether a claim is supported by the passage.", "fact")),
        ("fact_qa_fit_v1", LanguageTaskSpec("fact_qa_fit_v1", "Decide whether an answer fits a grounded factual question.", "fact")),
        ("procedure_next_step_fit_v1", LanguageTaskSpec("procedure_next_step_fit_v1", "Choose the correct next step in a procedure.", "procedure")),
        ("story_continuation_fit_v1", LanguageTaskSpec("story_continuation_fit_v1", "Choose the coherent continuation of a short story.", "story")),
        ("reasoning_answer_fit_v1", LanguageTaskSpec("reasoning_answer_fit_v1", "Choose the correct answer to a language-based reasoning question.", "reasoning")),
        ("reference_resolution_fit_v1", LanguageTaskSpec("reference_resolution_fit_v1", "Resolve a textual reference from context.", "reasoning")),
    )
)

GENRE_NAMES = tuple(sorted({spec.genre for spec in TASK_SPECS.values()}))
TASK_INDEX = {name: idx for idx, name in enumerate(TASK_SPECS)}
GENRE_INDEX = {name: idx for idx, name in enumerate(GENRE_NAMES)}
CONTEXT_DIM = len(TASK_SPECS) + len(GENRE_NAMES) + 4


def _jsonl_read(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _split_for_source(source_id: str) -> str:
    bucket = int(hashlib.sha256(source_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "val"
    return "test"


def _build_vocab(train_texts: list[str], max_vocab_size: int = MAX_VOCAB_SIZE) -> dict[str, int]:
    counts = Counter()
    for text in train_texts:
        counts.update(_tokenize(text))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, _ in counts.most_common(max(0, max_vocab_size - len(vocab))):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def _encode_text(text: str, vocab: dict[str, int], max_seq_len: int) -> tuple[list[int], int, int]:
    tokens = _tokenize(text)
    ids = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens[:max_seq_len]]
    oov = sum(1 for token in tokens[:max_seq_len] if token not in vocab)
    if len(ids) < max_seq_len:
        ids.extend([vocab[PAD_TOKEN]] * (max_seq_len - len(ids)))
    return ids, min(len(tokens), max_seq_len), oov


def _context_vector(task_name: str, genre: str, num_tokens: int, prompt_tokens: int, candidate_tokens: int, max_seq_len: int) -> list[float]:
    vector = [0.0] * CONTEXT_DIM
    vector[TASK_INDEX[task_name]] = 1.0
    genre_offset = len(TASK_SPECS)
    vector[genre_offset + GENRE_INDEX[genre]] = 1.0
    feature_offset = genre_offset + len(GENRE_NAMES)
    vector[feature_offset + 0] = min(1.0, num_tokens / float(max_seq_len))
    vector[feature_offset + 1] = min(1.0, prompt_tokens / float(max_seq_len))
    vector[feature_offset + 2] = min(1.0, candidate_tokens / float(max_seq_len))
    vector[feature_offset + 3] = min(1.0, abs(prompt_tokens - candidate_tokens) / float(max_seq_len))
    return vector


def _make_example(
    *,
    example_id: str,
    source_id: str,
    task_name: str,
    genre: str,
    prompt_text: str,
    candidate_text: str,
    label: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    full_text = f"task: {task_name}\nprompt:\n{prompt_text}\ncandidate:\n{candidate_text}"
    return {
        "id": example_id,
        "source_id": source_id,
        "task": task_name,
        "genre": genre,
        "text": full_text,
        "prompt_text": prompt_text,
        "candidate_text": candidate_text,
        "label": int(label),
        "metadata": metadata,
    }


def _compile_dialogues(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        prompt_text = f"topic: {row['topic']}\ntitle: {row['title']}\n" + "\n".join(f"turn {idx+1}: {turn}" for idx, turn in enumerate(row["context"]))
        examples.append(
            _make_example(
                example_id=f"{row['id']}::dialogue::pos",
                source_id=row["id"],
                task_name="dialogue_response_fit_v1",
                genre="dialogue",
                prompt_text=prompt_text,
                candidate_text=row["target"],
                label=1,
                metadata={"style": row["notes"]["style"], "topic": row["topic"]},
            )
        )
        for idx, candidate in enumerate(row["hard_negatives"]):
            examples.append(
                _make_example(
                    example_id=f"{row['id']}::dialogue::neg{idx}",
                    source_id=row["id"],
                    task_name="dialogue_response_fit_v1",
                    genre="dialogue",
                    prompt_text=prompt_text,
                    candidate_text=candidate,
                    label=0,
                    metadata={"style": row["notes"]["style"], "topic": row["topic"]},
                )
            )
    return examples


def _compile_facts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        passage = row["passage"]
        claim_prompt = f"topic: {row['topic']}\npassage:\n{passage}\nclaim:"
        examples.append(_make_example(example_id=f"{row['id']}::claim::pos", source_id=row["id"], task_name="fact_claim_fit_v1", genre="fact", prompt_text=claim_prompt, candidate_text=row["claim_true"], label=1, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::claim::neg", source_id=row["id"], task_name="fact_claim_fit_v1", genre="fact", prompt_text=claim_prompt, candidate_text=row["claim_false"], label=0, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
        for qa_idx, qa in enumerate(row["qa"]):
            qa_prompt = f"topic: {row['topic']}\npassage:\n{passage}\nquestion: {qa['question']}\nanswer:"
            examples.append(_make_example(example_id=f"{row['id']}::qa{qa_idx}::pos", source_id=row["id"], task_name="fact_qa_fit_v1", genre="fact", prompt_text=qa_prompt, candidate_text=qa["answer"], label=1, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
            examples.append(_make_example(example_id=f"{row['id']}::qa{qa_idx}::neg", source_id=row["id"], task_name="fact_qa_fit_v1", genre="fact", prompt_text=qa_prompt, candidate_text=qa["wrong_answer"], label=0, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
    return examples


def _compile_procedures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        prompt_text = f"topic: {row['topic']}\nsteps so far:\n" + "\n".join(f"{idx+1}. {step}" for idx, step in enumerate(row["steps"]))
        examples.append(_make_example(example_id=f"{row['id']}::procedure::pos", source_id=row["id"], task_name="procedure_next_step_fit_v1", genre="procedure", prompt_text=prompt_text, candidate_text=row["good_next"], label=1, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::procedure::neg_bad", source_id=row["id"], task_name="procedure_next_step_fit_v1", genre="procedure", prompt_text=prompt_text, candidate_text=row["bad_next"], label=0, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::procedure::neg_fail", source_id=row["id"], task_name="procedure_next_step_fit_v1", genre="procedure", prompt_text=prompt_text, candidate_text=row["failure_case"], label=0, metadata={"domain": row["notes"]["domain"], "topic": row["topic"]}))
    return examples


def _compile_stories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        prompt_text = f"topic: {row['topic']}\ncharacters: {', '.join(row['characters'])}\nsetup:\n{row['setup']}\ncontinuation:"
        examples.append(_make_example(example_id=f"{row['id']}::story::pos", source_id=row["id"], task_name="story_continuation_fit_v1", genre="story", prompt_text=prompt_text, candidate_text=row["continuation_true"], label=1, metadata={"style": row["notes"]["style"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::story::neg", source_id=row["id"], task_name="story_continuation_fit_v1", genre="story", prompt_text=prompt_text, candidate_text=row["continuation_false"], label=0, metadata={"style": row["notes"]["style"], "topic": row["topic"]}))
    return examples


def _compile_reasoning(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        answer_prompt = f"topic: {row['topic']}\npremise:\n{row['premise']}\nquestion: {row['question']}\nanswer:"
        examples.append(_make_example(example_id=f"{row['id']}::reason::pos", source_id=row["id"], task_name="reasoning_answer_fit_v1", genre="reasoning", prompt_text=answer_prompt, candidate_text=row["answer_true"], label=1, metadata={"reasoning_type": row["notes"]["reasoning_type"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::reason::neg", source_id=row["id"], task_name="reasoning_answer_fit_v1", genre="reasoning", prompt_text=answer_prompt, candidate_text=row["answer_false"], label=0, metadata={"reasoning_type": row["notes"]["reasoning_type"], "topic": row["topic"]}))
        reference_span = row.get("reference_span", row.get("reference_text", "the marked reference"))
        ref_prompt = (
            f"topic: {row['topic']}\npremise:\n{row['premise']}\n"
            f"reference: {reference_span}\nquestion: what does the reference point to?\nanswer:"
        )
        examples.append(_make_example(example_id=f"{row['id']}::ref::pos", source_id=row["id"], task_name="reference_resolution_fit_v1", genre="reasoning", prompt_text=ref_prompt, candidate_text=row["reference_true"], label=1, metadata={"reasoning_type": row["notes"]["reasoning_type"], "topic": row["topic"]}))
        examples.append(_make_example(example_id=f"{row['id']}::ref::neg", source_id=row["id"], task_name="reference_resolution_fit_v1", genre="reasoning", prompt_text=ref_prompt, candidate_text=row["reference_false"], label=0, metadata={"reasoning_type": row["notes"]["reasoning_type"], "topic": row["topic"]}))
    return examples


def load_corpus_shards(corpus_dir: Path) -> dict[str, list[dict[str, Any]]]:
    missing = [name for name in REQUIRED_SHARDS if not (corpus_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required corpus shards: {missing}")
    return {
        "dialogues": _jsonl_read(corpus_dir / "dialogues.jsonl"),
        "facts": _jsonl_read(corpus_dir / "facts.jsonl"),
        "procedures": _jsonl_read(corpus_dir / "procedures.jsonl"),
        "stories": _jsonl_read(corpus_dir / "stories.jsonl"),
        "reasoning": _jsonl_read(corpus_dir / "reasoning.jsonl"),
    }


def compile_language_examples(corpus_dir: Path) -> list[dict[str, Any]]:
    shards = load_corpus_shards(corpus_dir)
    examples: list[dict[str, Any]] = []
    examples.extend(_compile_dialogues(shards["dialogues"]))
    examples.extend(_compile_facts(shards["facts"]))
    examples.extend(_compile_procedures(shards["procedures"]))
    examples.extend(_compile_stories(shards["stories"]))
    examples.extend(_compile_reasoning(shards["reasoning"]))
    return examples


def _augment_task_examples(task_examples: list[dict[str, Any]], task_name: str, split_name: str) -> list[dict[str, Any]]:
    augmented = list(task_examples)
    cross_negatives = CROSS_NEGATIVE_PER_POS.get(task_name, 0)
    if cross_negatives <= 0:
        return augmented

    positives = [example for example in task_examples if int(example["label"]) == 1]
    if len(positives) < 2:
        return augmented

    for positive in positives:
        pool = [
            candidate for candidate in positives
            if candidate["source_id"] != positive["source_id"] and candidate["candidate_text"] != positive["candidate_text"]
        ]
        if not pool:
            continue
        ranked_pool = sorted(
            pool,
            key=lambda candidate: hashlib.sha256(f"{split_name}::{positive['id']}::{candidate['id']}".encode("utf-8")).hexdigest(),
        )
        for idx, candidate in enumerate(ranked_pool[:cross_negatives]):
            augmented.append(
                _make_example(
                    example_id=f"{positive['id']}::xneg{idx}",
                    source_id=positive["source_id"],
                    task_name=positive["task"],
                    genre=positive["genre"],
                    prompt_text=positive["prompt_text"],
                    candidate_text=candidate["candidate_text"],
                    label=0,
                    metadata={
                        **positive["metadata"],
                        "cross_negative": True,
                        "cross_negative_source": candidate["source_id"],
                        "cross_negative_task": task_name,
                    },
                )
            )
    return augmented


def prepare_language_suite(root: Path, *, max_vocab_size: int = MAX_VOCAB_SIZE, max_seq_len: int = MAX_SEQ_LEN) -> dict[str, Any]:
    root = Path(root)
    corpus_dir = root / "corpus"
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    examples = compile_language_examples(corpus_dir)
    split_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        split_examples[_split_for_source(example["source_id"])].append(example)

    vocab = _build_vocab([example["text"] for example in split_examples["train"]], max_vocab_size=max_vocab_size)
    vocab_path = root / "vocab.json"
    vocab_path.write_text(json.dumps({"tokens": vocab, "max_seq_len": max_seq_len}, indent=2), encoding="utf-8")

    manifest_tasks: list[dict[str, Any]] = []
    for task_name, spec in TASK_SPECS.items():
        task_root = data_root / task_name
        splits_dir = task_root / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "spec": {
                "name": task_name,
                "description": spec.description,
                "genre": spec.genre,
                "context_dim": CONTEXT_DIM,
                "max_seq_len": max_seq_len,
                "vocab_size": len(vocab),
            },
            "vocab_path": str(vocab_path),
            "splits": {},
        }
        for split_name in ("train", "val", "test"):
            task_examples = [example for example in split_examples[split_name] if example["task"] == task_name]
            task_examples = _augment_task_examples(task_examples, task_name, split_name)
            token_rows: list[list[int]] = []
            context_rows: list[list[float]] = []
            labels: list[float] = []
            metadata_rows: list[dict[str, Any]] = []
            for example in task_examples:
                token_ids, num_tokens, oov = _encode_text(example["text"], vocab, max_seq_len)
                prompt_tokens = len(_tokenize(example["prompt_text"]))
                candidate_tokens = len(_tokenize(example["candidate_text"]))
                token_rows.append(token_ids)
                context_rows.append(_context_vector(task_name, example["genre"], num_tokens, min(prompt_tokens, max_seq_len), min(candidate_tokens, max_seq_len), max_seq_len))
                labels.append(float(example["label"]))
                metadata_rows.append({"id": example["id"], "source_id": example["source_id"], "task": example["task"], "genre": example["genre"], "label": example["label"], "num_tokens": num_tokens, "oov_tokens": oov, "metadata": example["metadata"], "text": example["text"]})

            split_path = splits_dir / f"{split_name}.pt"
            payload = {
                "x": torch.tensor(token_rows, dtype=torch.long) if token_rows else torch.zeros((0, max_seq_len), dtype=torch.long),
                "context": torch.tensor(context_rows, dtype=torch.float32) if context_rows else torch.zeros((0, CONTEXT_DIM), dtype=torch.float32),
                "y": torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0,), dtype=torch.float32),
            }
            torch.save(payload, split_path)
            _jsonl_write(task_root / f"{split_name}_metadata.jsonl", metadata_rows)
            source_count = len({row["source_id"] for row in metadata_rows})
            positive_count = int(sum(row["label"] for row in metadata_rows))
            negative_count = int(len(metadata_rows) - positive_count)
            mean_tokens = float(sum(row["num_tokens"] for row in metadata_rows) / len(metadata_rows)) if metadata_rows else 0.0
            mean_oov = float(sum(row["oov_tokens"] for row in metadata_rows) / len(metadata_rows)) if metadata_rows else 0.0
            unique_topics = sorted({str(row["metadata"].get("topic", "")) for row in metadata_rows if row["metadata"].get("topic")})
            manifest["splits"][split_name] = {
                "path": str(split_path),
                "sha256": _sha256(split_path),
                "size": len(metadata_rows),
                "source_count": source_count,
                "positive_count": positive_count,
                "negative_count": negative_count,
                "mean_tokens": mean_tokens,
                "mean_oov_tokens": mean_oov,
                "unique_topics": unique_topics,
            }

        manifest_path = task_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest_tasks.append({"task": task_name, "task_root": str(task_root), "manifest_path": str(manifest_path), "manifest_sha256": _sha256(manifest_path), "description": spec.description, "genre": spec.genre})

    suite_manifest = {
        "suite_name": "handwritten_language_suite_v1",
        "vocab_size": len(vocab),
        "context_dim": CONTEXT_DIM,
        "max_seq_len": max_seq_len,
        "tasks": manifest_tasks,
        "required_shards": list(REQUIRED_SHARDS),
    }
    (root / "suite_manifest.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
    return suite_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\language_benchmark")
    parser.add_argument("--max-vocab-size", type=int, default=MAX_VOCAB_SIZE)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    args = parser.parse_args()
    manifest = prepare_language_suite(Path(args.root), max_vocab_size=args.max_vocab_size, max_seq_len=args.max_seq_len)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
