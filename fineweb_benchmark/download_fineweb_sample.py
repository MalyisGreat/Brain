from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


WORD_PATTERN = re.compile(r"\b\w+\b")


def _word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def download_fineweb_sample(
    root: Path,
    *,
    config_name: str = "sample-10BT",
    target_words: int = 500_000,
    min_language_score: float = 0.9,
    min_doc_words: int = 120,
    output_name: str | None = None,
) -> dict[str, Any]:
    root = Path(root)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if output_name is None:
        word_label = f"{max(1, target_words // 1000)}k"
        config_label = config_name.replace("/", "_")
        output_name = f"finewebedu_{config_label}_{word_label}.jsonl"
    output_path = raw_dir / output_name

    stream = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=config_name,
        split="train",
        streaming=True,
    )

    total_words = 0
    kept_docs = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in stream:
            if row.get("language") != "en":
                continue
            if float(row.get("language_score", 0.0)) < min_language_score:
                continue
            text = str(row.get("text", "")).strip()
            words = _word_count(text)
            if words < min_doc_words:
                continue

            payload = {
                "id": row["id"],
                "url": row.get("url"),
                "dump": row.get("dump"),
                "file_path": row.get("file_path"),
                "language": row.get("language"),
                "language_score": float(row.get("language_score", 0.0)),
                "token_count": int(row.get("token_count", 0)),
                "score": float(row.get("score", 0.0)),
                "int_score": int(row.get("int_score", 0)),
                "word_count": words,
                "text": text,
            }
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
            total_words += words
            kept_docs += 1
            if total_words >= target_words:
                break

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config_name": config_name,
        "target_words": target_words,
        "collected_words": total_words,
        "documents": kept_docs,
        "min_language_score": min_language_score,
        "min_doc_words": min_doc_words,
        "output_name": output_name,
        "output_path": str(output_path),
    }
    (raw_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument("--config-name", default="sample-10BT")
    parser.add_argument("--target-words", type=int, default=500_000)
    parser.add_argument("--min-language-score", type=float, default=0.9)
    parser.add_argument("--min-doc-words", type=int, default=120)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()
    manifest = download_fineweb_sample(
        Path(args.root),
        config_name=args.config_name,
        target_words=args.target_words,
        min_language_score=args.min_language_score,
        min_doc_words=args.min_doc_words,
        output_name=args.output_name,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
