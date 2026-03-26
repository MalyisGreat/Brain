from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.fineweb_tasks import RAW_SAMPLE_RELATIVE_PATH, _jsonl_read, _sha256, _split_for_doc


PAD_ID = 0
BYTE_OFFSET = 1
VOCAB_SIZE = 257


@dataclass(frozen=True)
class CausalLMSpec:
    name: str = "finewebedu_byte_causal_lm_v1"
    seq_len: int = 128
    train_stride: int = 128
    eval_stride: int = 64
    context_dim: int = 4
    max_train_bytes: int | None = None
    max_eval_bytes: int = 262_144
    raw_sample_relative_path: str = RAW_SAMPLE_RELATIVE_PATH


def _encode_bytes(text: str) -> list[int]:
    return [int(value) + BYTE_OFFSET for value in text.encode("utf-8", errors="ignore")]


def _collect_split_bytes(root: Path, split_name: str, max_bytes: int | None, raw_sample_relative_path: str) -> list[int]:
    raw_path = root / raw_sample_relative_path
    rows = _jsonl_read(raw_path)
    chunks: list[int] = []
    for row in rows:
        if _split_for_doc(str(row["id"])) != split_name:
            continue
        doc_bytes = _encode_bytes(str(row["text"]))
        if not doc_bytes:
            continue
        doc_bytes.extend(_encode_bytes("\n\n"))
        if max_bytes is not None and (len(chunks) + len(doc_bytes)) > max_bytes:
            remaining = max(0, max_bytes - len(chunks))
            chunks.extend(doc_bytes[:remaining])
            break
        chunks.extend(doc_bytes)
    if len(chunks) < 2:
        raise ValueError(f"Not enough bytes for split {split_name}.")
    return chunks


def _pad(sequence: list[int], target_len: int) -> list[int]:
    if len(sequence) >= target_len:
        return sequence[:target_len]
    return sequence + ([PAD_ID] * (target_len - len(sequence)))


def _build_train_windows(tokens: list[int], seq_len: int, stride: int, context_dim: int) -> dict[str, torch.Tensor]:
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    mask_rows: list[list[float]] = []

    for start in range(0, max(1, len(tokens) - 1), max(1, stride)):
        window = tokens[start : start + seq_len + 1]
        if len(window) < 2:
            break
        inputs = window[:-1]
        targets = window[1:]
        valid = len(targets)
        input_rows.append(_pad(inputs, seq_len))
        target_rows.append(_pad(targets, seq_len))
        mask_rows.append(([1.0] * valid) + ([0.0] * (seq_len - valid)))
        if start + seq_len + 1 >= len(tokens):
            break

    count = len(input_rows)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "target_ids": torch.tensor(target_rows, dtype=torch.long),
        "loss_mask": torch.tensor(mask_rows, dtype=torch.float32),
        "context": torch.zeros(count, context_dim, dtype=torch.float32),
    }


def _build_eval_windows(tokens: list[int], seq_len: int, stride: int, context_dim: int) -> dict[str, torch.Tensor]:
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    mask_rows: list[list[float]] = []
    prev_end = 0

    for begin in range(0, max(1, len(tokens) - 1), max(1, stride)):
        end = min(begin + seq_len + 1, len(tokens))
        window = tokens[begin:end]
        if len(window) < 2:
            break
        inputs = window[:-1]
        targets = window[1:]
        valid = len(targets)
        local_from = max(prev_end - begin - 1, 0)
        local_from = min(local_from, valid)
        loss_mask = ([0.0] * local_from) + ([1.0] * (valid - local_from)) + ([0.0] * (seq_len - valid))
        input_rows.append(_pad(inputs, seq_len))
        target_rows.append(_pad(targets, seq_len))
        mask_rows.append(loss_mask)
        prev_end = end
        if end >= len(tokens):
            break

    count = len(input_rows)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "target_ids": torch.tensor(target_rows, dtype=torch.long),
        "loss_mask": torch.tensor(mask_rows, dtype=torch.float32),
        "context": torch.zeros(count, context_dim, dtype=torch.float32),
    }


def build_causal_lm_suite(
    root: Path,
    *,
    output_dir: Path | None = None,
    spec: CausalLMSpec | None = None,
) -> dict[str, Any]:
    root = Path(root)
    spec = spec or CausalLMSpec()
    output_root = output_dir or (root / "causal_lm_data")
    output_root.mkdir(parents=True, exist_ok=True)

    split_bytes = {
        "train": _collect_split_bytes(root, "train", spec.max_train_bytes, spec.raw_sample_relative_path),
        "val": _collect_split_bytes(root, "val", spec.max_eval_bytes, spec.raw_sample_relative_path),
        "test": _collect_split_bytes(root, "test", spec.max_eval_bytes, spec.raw_sample_relative_path),
    }
    payloads = {
        "train": _build_train_windows(split_bytes["train"], spec.seq_len, spec.train_stride, spec.context_dim),
        "val": _build_eval_windows(split_bytes["val"], spec.seq_len, spec.eval_stride, spec.context_dim),
        "test": _build_eval_windows(split_bytes["test"], spec.seq_len, spec.eval_stride, spec.context_dim),
    }

    manifest: dict[str, Any] = {
        "spec": asdict(spec),
        "vocab_size": VOCAB_SIZE,
        "pad_id": PAD_ID,
        "byte_offset": BYTE_OFFSET,
        "raw_sample_path": str((root / spec.raw_sample_relative_path).resolve()),
        "raw_sample_sha256": _sha256(root / spec.raw_sample_relative_path),
        "splits": {},
    }

    for split_name, payload in payloads.items():
        split_path = output_root / f"{split_name}.pt"
        torch.save(payload, split_path)
        manifest["splits"][split_name] = {
            "path": str(split_path.resolve()),
            "sha256": _sha256(split_path),
            "windows": int(payload["input_ids"].shape[0]),
            "tokens": int(payload["loss_mask"].sum().item()),
            "bytes": len(split_bytes[split_name]),
        }

    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "BYTE_OFFSET",
    "CausalLMSpec",
    "PAD_ID",
    "VOCAB_SIZE",
    "build_causal_lm_suite",
]
