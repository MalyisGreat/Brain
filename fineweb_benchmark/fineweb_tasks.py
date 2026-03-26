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
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
MAX_VOCAB_SIZE = 4096
MAX_SEQ_LEN = 192
DEFAULT_MAX_SOURCES_PER_TASK = 180
RAW_SAMPLE_RELATIVE_PATH = "raw/finewebedu_sample_500k.jsonl"

STOPWORDS = {
    "about", "after", "again", "against", "almost", "also", "although", "among", "because", "before", "being",
    "between", "could", "every", "first", "from", "have", "into", "just", "later", "might", "other", "their",
    "there", "these", "thing", "those", "through", "under", "until", "where", "which", "while", "would",
}

CROSS_NEGATIVE_PER_POS = {
    "next_sentence_fit_v1": 2,
    "middle_sentence_fit_v1": 2,
    "next_span_fit_v1": 2,
    "masked_word_fit_v1": 3,
}


@dataclass(frozen=True)
class FineWebTaskSpec:
    name: str
    description: str


TASK_SPECS: "OrderedDict[str, FineWebTaskSpec]" = OrderedDict(
    (
        ("next_sentence_fit_v1", FineWebTaskSpec("next_sentence_fit_v1", "Choose the true next sentence for a natural-text prefix.")),
        ("middle_sentence_fit_v1", FineWebTaskSpec("middle_sentence_fit_v1", "Choose the sentence that fits between the surrounding context.")),
        ("next_span_fit_v1", FineWebTaskSpec("next_span_fit_v1", "Choose the true next span for a longer passage prefix.")),
        ("masked_word_fit_v1", FineWebTaskSpec("masked_word_fit_v1", "Choose the correct masked content word for a sentence.")),
    )
)

TASK_INDEX = {name: idx for idx, name in enumerate(TASK_SPECS)}
CONTEXT_DIM = len(TASK_SPECS) + 4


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


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_for_doc(doc_id: str) -> str:
    bucket = int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "val"
    return "test"


def _split_sentences(text: str) -> list[str]:
    normalized = _normalize_text(text)
    pieces = [piece.strip() for piece in SENTENCE_SPLIT_PATTERN.split(normalized)]
    sentences = []
    for piece in pieces:
        words = piece.split()
        if 6 <= len(words) <= 60:
            sentences.append(piece)
    return sentences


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


def _context_vector(task_name: str, num_tokens: int, prompt_tokens: int, candidate_tokens: int, max_seq_len: int) -> list[float]:
    vector = [0.0] * CONTEXT_DIM
    vector[TASK_INDEX[task_name]] = 1.0
    offset = len(TASK_SPECS)
    vector[offset + 0] = min(1.0, num_tokens / float(max_seq_len))
    vector[offset + 1] = min(1.0, prompt_tokens / float(max_seq_len))
    vector[offset + 2] = min(1.0, candidate_tokens / float(max_seq_len))
    vector[offset + 3] = min(1.0, abs(prompt_tokens - candidate_tokens) / float(max_seq_len))
    return vector


def _make_example(
    *,
    example_id: str,
    group_id: str,
    split_id: str,
    task_name: str,
    prompt_text: str,
    candidate_text: str,
    label: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    full_text = f"task: {task_name}\nprompt:\n{prompt_text}\ncandidate:\n{candidate_text}"
    return {
        "id": example_id,
        "group_id": group_id,
        "split_id": split_id,
        "task": task_name,
        "text": full_text,
        "prompt_text": prompt_text,
        "candidate_text": candidate_text,
        "label": int(label),
        "metadata": metadata,
    }


def _hash_index(key: str, upper: int) -> int:
    if upper <= 0:
        return 0
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % upper


def _pick_other_sentence(sentences: list[str], forbidden: set[int], key: str) -> str | None:
    candidates = [sentence for idx, sentence in enumerate(sentences) if idx not in forbidden]
    if not candidates:
        return None
    return candidates[_hash_index(key, len(candidates))]


def _generate_next_sentence_example(doc: dict[str, Any]) -> dict[str, Any] | None:
    sentences = _split_sentences(doc["text"])
    if len(sentences) < 4:
        return None
    anchor = 2 + _hash_index(f"{doc['id']}::next_sentence", len(sentences) - 2)
    prefix = " ".join(sentences[max(0, anchor - 2) : anchor])
    true_candidate = sentences[anchor]
    false_candidate = _pick_other_sentence(sentences, {anchor, anchor - 1, anchor - 2}, f"{doc['id']}::next_sentence::neg")
    if false_candidate is None:
        return None
    group_id = f"{doc['id']}::next_sentence"
    prompt_text = f"document topic cue:\n{prefix}\nnext sentence:"
    return {
        "pos": _make_example(
            example_id=f"{group_id}::pos",
            group_id=group_id,
            split_id=doc["id"],
            task_name="next_sentence_fit_v1",
            prompt_text=prompt_text,
            candidate_text=true_candidate,
            label=1,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "next_sentence"},
        ),
        "neg": _make_example(
            example_id=f"{group_id}::neg0",
            group_id=group_id,
            split_id=doc["id"],
            task_name="next_sentence_fit_v1",
            prompt_text=prompt_text,
            candidate_text=false_candidate,
            label=0,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "next_sentence"},
        ),
    }


def _generate_middle_sentence_example(doc: dict[str, Any]) -> dict[str, Any] | None:
    sentences = _split_sentences(doc["text"])
    if len(sentences) < 5:
        return None
    middle = 1 + _hash_index(f"{doc['id']}::middle_sentence", len(sentences) - 2)
    before = sentences[middle - 1]
    after = sentences[middle + 1]
    true_candidate = sentences[middle]
    false_candidate = _pick_other_sentence(sentences, {middle - 1, middle, middle + 1}, f"{doc['id']}::middle_sentence::neg")
    if false_candidate is None:
        return None
    group_id = f"{doc['id']}::middle_sentence"
    prompt_text = f"previous sentence:\n{before}\nfollowing sentence:\n{after}\nmissing middle sentence:"
    return {
        "pos": _make_example(
            example_id=f"{group_id}::pos",
            group_id=group_id,
            split_id=doc["id"],
            task_name="middle_sentence_fit_v1",
            prompt_text=prompt_text,
            candidate_text=true_candidate,
            label=1,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "middle_sentence"},
        ),
        "neg": _make_example(
            example_id=f"{group_id}::neg0",
            group_id=group_id,
            split_id=doc["id"],
            task_name="middle_sentence_fit_v1",
            prompt_text=prompt_text,
            candidate_text=false_candidate,
            label=0,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "middle_sentence"},
        ),
    }


def _generate_next_span_example(doc: dict[str, Any]) -> dict[str, Any] | None:
    words = _normalize_text(doc["text"]).split()
    if len(words) < 150:
        return None
    span_prompt = 80
    span_candidate = 24
    max_start = len(words) - (span_prompt + span_candidate + span_candidate)
    if max_start <= 0:
        return None
    start = _hash_index(f"{doc['id']}::next_span", max_start)
    prompt_words = words[start : start + span_prompt]
    true_candidate = words[start + span_prompt : start + span_prompt + span_candidate]
    neg_start = start + span_prompt + span_candidate
    false_candidate = words[neg_start : neg_start + span_candidate]
    if len(false_candidate) < span_candidate:
        return None
    group_id = f"{doc['id']}::next_span"
    prompt_text = f"passage prefix:\n{' '.join(prompt_words)}\nnext span:"
    return {
        "pos": _make_example(
            example_id=f"{group_id}::pos",
            group_id=group_id,
            split_id=doc["id"],
            task_name="next_span_fit_v1",
            prompt_text=prompt_text,
            candidate_text=" ".join(true_candidate),
            label=1,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "next_span"},
        ),
        "neg": _make_example(
            example_id=f"{group_id}::neg0",
            group_id=group_id,
            split_id=doc["id"],
            task_name="next_span_fit_v1",
            prompt_text=prompt_text,
            candidate_text=" ".join(false_candidate),
            label=0,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "next_span"},
        ),
    }


def _pick_maskable_word(sentence: str) -> tuple[str, str] | None:
    raw_tokens = sentence.split()
    candidates = []
    for idx, token in enumerate(raw_tokens):
        cleaned = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", token)
        if len(cleaned) >= 5 and cleaned.lower() not in STOPWORDS and cleaned.isalpha():
            candidates.append((idx, cleaned))
    if not candidates:
        return None
    idx, word = max(candidates, key=lambda item: (len(item[1]), -item[0]))
    masked = list(raw_tokens)
    masked[idx] = "[MASK]"
    return " ".join(masked), word


def _pick_wrong_word(sentence: str, true_word: str) -> str | None:
    raw_tokens = sentence.split()
    candidates = []
    for token in raw_tokens:
        cleaned = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", token)
        if (
            len(cleaned) >= 4
            and cleaned.lower() != true_word.lower()
            and cleaned.lower() not in STOPWORDS
            and cleaned.isalpha()
        ):
            candidates.append(cleaned)
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda token: (abs(len(token) - len(true_word)), token))
    return ranked[0]


def _generate_masked_word_example(doc: dict[str, Any]) -> dict[str, Any] | None:
    sentences = _split_sentences(doc["text"])
    maskable = []
    for sentence in sentences:
        masked = _pick_maskable_word(sentence)
        if masked is not None:
            maskable.append((sentence, masked[0], masked[1]))
    if not maskable:
        return None
    sentence, masked_sentence, true_word = maskable[_hash_index(f"{doc['id']}::masked_word", len(maskable))]
    false_word = _pick_wrong_word(sentence, true_word)
    if false_word is None:
        return None
    group_id = f"{doc['id']}::masked_word"
    prompt_text = f"fill the masked content word in the sentence:\n{masked_sentence}\nword:"
    return {
        "pos": _make_example(
            example_id=f"{group_id}::pos",
            group_id=group_id,
            split_id=doc["id"],
            task_name="masked_word_fit_v1",
            prompt_text=prompt_text,
            candidate_text=true_word,
            label=1,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "masked_word"},
        ),
        "neg": _make_example(
            example_id=f"{group_id}::neg0",
            group_id=group_id,
            split_id=doc["id"],
            task_name="masked_word_fit_v1",
            prompt_text=prompt_text,
            candidate_text=false_word,
            label=0,
            metadata={"url": doc.get("url"), "word_count": doc.get("word_count"), "source_task": "masked_word"},
        ),
    }


TASK_GENERATORS = {
    "next_sentence_fit_v1": _generate_next_sentence_example,
    "middle_sentence_fit_v1": _generate_middle_sentence_example,
    "next_span_fit_v1": _generate_next_span_example,
    "masked_word_fit_v1": _generate_masked_word_example,
}


def load_raw_docs(root: Path) -> list[dict[str, Any]]:
    raw_path = root / RAW_SAMPLE_RELATIVE_PATH
    if not raw_path.exists():
        raise FileNotFoundError(f"FineWebEdu raw sample not found: {raw_path}")
    return _jsonl_read(raw_path)


def compile_fineweb_examples(root: Path, *, max_sources_per_task: int = DEFAULT_MAX_SOURCES_PER_TASK) -> list[dict[str, Any]]:
    docs = load_raw_docs(root)
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in TASK_SPECS}
    source_counts: dict[str, int] = {name: 0 for name in TASK_SPECS}
    for doc in docs:
        for task_name, generator in TASK_GENERATORS.items():
            if source_counts[task_name] >= max_sources_per_task:
                continue
            generated = generator(doc)
            if generated is None:
                continue
            collected[task_name].append(generated["pos"])
            collected[task_name].append(generated["neg"])
            source_counts[task_name] += 1
        if all(source_counts[name] >= max_sources_per_task for name in TASK_SPECS):
            break
    examples: list[dict[str, Any]] = []
    for task_name in TASK_SPECS:
        examples.extend(collected[task_name])
    return examples


def _augment_task_examples(task_examples: list[dict[str, Any]], task_name: str, split_name: str) -> list[dict[str, Any]]:
    augmented = list(task_examples)
    cross_negatives = CROSS_NEGATIVE_PER_POS.get(task_name, 0)
    positives = [example for example in task_examples if int(example["label"]) == 1]
    if cross_negatives <= 0 or len(positives) < 2:
        return augmented
    for positive in positives:
        pool = [
            candidate for candidate in positives
            if candidate["group_id"] != positive["group_id"] and candidate["candidate_text"] != positive["candidate_text"]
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
                    group_id=positive["group_id"],
                    split_id=positive["split_id"],
                    task_name=positive["task"],
                    prompt_text=positive["prompt_text"],
                    candidate_text=candidate["candidate_text"],
                    label=0,
                    metadata={
                        **positive["metadata"],
                        "cross_negative": True,
                        "cross_negative_group": candidate["group_id"],
                    },
                )
            )
    return augmented


def prepare_fineweb_suite(
    root: Path,
    *,
    max_sources_per_task: int = DEFAULT_MAX_SOURCES_PER_TASK,
    max_vocab_size: int = MAX_VOCAB_SIZE,
    max_seq_len: int = MAX_SEQ_LEN,
) -> dict[str, Any]:
    root = Path(root)
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    examples = compile_fineweb_examples(root, max_sources_per_task=max_sources_per_task)
    split_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        split_examples[_split_for_doc(example["split_id"])].append(example)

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
                context_rows.append(_context_vector(task_name, num_tokens, min(prompt_tokens, max_seq_len), min(candidate_tokens, max_seq_len), max_seq_len))
                labels.append(float(example["label"]))
                metadata_rows.append(
                    {
                        "id": example["id"],
                        "group_id": example["group_id"],
                        "split_id": example["split_id"],
                        "task": example["task"],
                        "label": example["label"],
                        "num_tokens": num_tokens,
                        "oov_tokens": oov,
                        "metadata": example["metadata"],
                        "text": example["text"],
                    }
                )

            split_path = splits_dir / f"{split_name}.pt"
            payload = {
                "x": torch.tensor(token_rows, dtype=torch.long) if token_rows else torch.zeros((0, max_seq_len), dtype=torch.long),
                "context": torch.tensor(context_rows, dtype=torch.float32) if context_rows else torch.zeros((0, CONTEXT_DIM), dtype=torch.float32),
                "y": torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0,), dtype=torch.float32),
            }
            torch.save(payload, split_path)
            _jsonl_write(task_root / f"{split_name}_metadata.jsonl", metadata_rows)
            positive_count = int(sum(row["label"] for row in metadata_rows))
            manifest["splits"][split_name] = {
                "path": str(split_path),
                "sha256": _sha256(split_path),
                "size": len(metadata_rows),
                "group_count": len({row["group_id"] for row in metadata_rows}),
                "doc_count": len({row["split_id"] for row in metadata_rows}),
                "positive_count": positive_count,
                "negative_count": len(metadata_rows) - positive_count,
            }

        manifest_path = task_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest_tasks.append(
            {
                "task": task_name,
                "task_root": str(task_root),
                "manifest_path": str(manifest_path),
                "manifest_sha256": _sha256(manifest_path),
                "description": spec.description,
            }
        )

    suite_manifest = {
        "suite_name": "finewebedu_small_language_suite_v1",
        "raw_sample_path": str(root / RAW_SAMPLE_RELATIVE_PATH),
        "vocab_size": len(vocab),
        "context_dim": CONTEXT_DIM,
        "max_seq_len": max_seq_len,
        "max_sources_per_task": max_sources_per_task,
        "tasks": manifest_tasks,
    }
    (root / "suite_manifest.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
    return suite_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument("--max-sources-per-task", type=int, default=DEFAULT_MAX_SOURCES_PER_TASK)
    parser.add_argument("--max-vocab-size", type=int, default=MAX_VOCAB_SIZE)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    args = parser.parse_args()
    manifest = prepare_fineweb_suite(
        Path(args.root),
        max_sources_per_task=args.max_sources_per_task,
        max_vocab_size=args.max_vocab_size,
        max_seq_len=args.max_seq_len,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
