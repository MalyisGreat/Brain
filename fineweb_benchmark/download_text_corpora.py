from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.download_fineweb_sample import download_fineweb_sample


WORD_PATTERN = re.compile(r"\b\w+\b")


def _word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def _iter_wikitext_texts(config_name: str) -> Iterable[dict[str, Any]]:
    stream = load_dataset("wikitext", name=config_name, split="train", streaming=True)
    for idx, row in enumerate(stream):
        text = str(row.get("text", "")).strip()
        if text:
            yield {"id": f"wikitext-{idx}", "text": text}


def _iter_tinystories_texts() -> Iterable[dict[str, Any]]:
    stream = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for idx, row in enumerate(stream):
        text = str(row.get("text", "")).strip()
        if text:
            yield {"id": f"tinystories-{idx}", "text": text}


def _iter_ultrachat_texts() -> Iterable[dict[str, Any]]:
    stream = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for idx, row in enumerate(stream):
        messages = row.get("messages") or []
        chunks: list[str] = []
        for message in messages:
            role = str(message.get("role", "")).strip().lower()
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            if role:
                chunks.append(f"{role}: {content}")
            else:
                chunks.append(content)
        text = "\n".join(chunks).strip()
        if text:
            yield {"id": f"ultrachat-{idx}", "text": text}


def _collect_stream(
    *,
    root: Path,
    output_name: str,
    target_words: int,
    min_doc_words: int,
    source_name: str,
    row_iter: Callable[[], Iterable[dict[str, Any]]],
) -> dict[str, Any]:
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / output_name

    total_words = 0
    kept_docs = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in row_iter():
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            words = _word_count(text)
            if words < min_doc_words:
                continue
            payload = {
                "id": row["id"],
                "source": source_name,
                "word_count": words,
                "text": text,
            }
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
            total_words += words
            kept_docs += 1
            if total_words >= target_words:
                break

    manifest = {
        "source": source_name,
        "target_words": target_words,
        "collected_words": total_words,
        "documents": kept_docs,
        "min_doc_words": min_doc_words,
        "output_name": output_name,
        "output_path": str(output_path),
    }
    manifest_path = raw_dir / f"{output_path.stem}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_corpora(root: Path, corpora: list[str], target_words: int) -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    for corpus in corpora:
        if corpus == "fineweb_edu":
            manifests.append(
                download_fineweb_sample(
                    root,
                    config_name="sample-10BT",
                    target_words=target_words,
                    min_language_score=0.95,
                    min_doc_words=160,
                    output_name=f"finewebedu_sample-10BT_{max(1, target_words // 1000)}k.jsonl",
                )
            )
        elif corpus == "wikitext":
            manifests.append(
                _collect_stream(
                    root=root,
                    output_name=f"wikitext103_raw_{max(1, target_words // 1000)}k.jsonl",
                    target_words=target_words,
                    min_doc_words=40,
                    source_name="wikitext/wikitext-103-raw-v1",
                    row_iter=lambda: _iter_wikitext_texts("wikitext-103-raw-v1"),
                )
            )
        elif corpus == "tinystories":
            manifests.append(
                _collect_stream(
                    root=root,
                    output_name=f"tinystories_{max(1, target_words // 1000)}k.jsonl",
                    target_words=target_words,
                    min_doc_words=80,
                    source_name="roneneldan/TinyStories",
                    row_iter=_iter_tinystories_texts,
                )
            )
        elif corpus == "ultrachat":
            manifests.append(
                _collect_stream(
                    root=root,
                    output_name=f"ultrachat_200k_{max(1, target_words // 1000)}k.jsonl",
                    target_words=target_words,
                    min_doc_words=80,
                    source_name="HuggingFaceH4/ultrachat_200k",
                    row_iter=_iter_ultrachat_texts,
                )
            )
        else:
            raise ValueError(f"Unknown corpus: {corpus}")
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument(
        "--corpora",
        nargs="+",
        default=["fineweb_edu", "wikitext", "tinystories", "ultrachat"],
    )
    parser.add_argument("--target-words", type=int, default=750_000)
    args = parser.parse_args()

    manifests = download_corpora(Path(args.root), args.corpora, args.target_words)
    print(json.dumps({"corpora": manifests}, indent=2))


if __name__ == "__main__":
    main()
