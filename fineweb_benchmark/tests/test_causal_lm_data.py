from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.causal_lm_data import CausalLMSpec, build_causal_lm_suite


def test_build_causal_lm_suite_shapes(tmp_path: Path) -> None:
    root = tmp_path / "fineweb"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    raw_path = raw / "finewebedu_sample_500k.jsonl"
    docs = [
        {"id": "doc-train-a", "text": "This is a short training document. " * 30},
        {"id": "doc-train-b", "text": "Another training document with enough bytes. " * 30},
        {"id": "doc-val-a", "text": "Validation bytes live here. " * 30},
        {"id": "doc-test-a", "text": "Testing bytes live here as well. " * 30},
    ]
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in docs:
            handle.write(json.dumps(row) + "\n")

    manifest = build_causal_lm_suite(
        root,
        output_dir=root / "causal_lm_data",
        spec=CausalLMSpec(seq_len=16, train_stride=8, eval_stride=8, max_eval_bytes=256),
    )
    assert manifest["vocab_size"] == 257
    train = torch.load(root / "causal_lm_data" / "train.pt", map_location="cpu")
    assert train["input_ids"].shape[1] == 16
    assert train["target_ids"].shape == train["input_ids"].shape
    assert train["loss_mask"].shape == train["input_ids"].shape
    assert train["context"].shape[1] == 4
