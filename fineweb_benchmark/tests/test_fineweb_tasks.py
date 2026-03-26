from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.fineweb_tasks import TASK_SPECS, prepare_fineweb_suite


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_prepare_fineweb_suite(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw" / "finewebedu_sample_500k.jsonl"
    docs = [
        {
            "id": f"doc_{idx}",
            "url": f"https://example.com/{idx}",
            "word_count": 240,
            "text": (
                "A curious engineer wrote careful notes about the river bridge inspection. "
                "The morning crew measured the steel joints before the traffic increased. "
                "Later the supervisor reviewed the sketches and marked a loose bolt for repair. "
                "After lunch the team returned with tools and finished the repair before dusk. "
                "A local reporter asked questions while the final safety check was completed."
            ),
        }
        for idx in range(12)
    ]
    _write_jsonl(raw_path, docs)

    manifest = prepare_fineweb_suite(tmp_path, max_sources_per_task=8, max_vocab_size=256, max_seq_len=96)
    assert manifest["suite_name"] == "finewebedu_small_language_suite_v1"
    assert set(task["task"] for task in manifest["tasks"]) == set(TASK_SPECS.keys())

    for task in manifest["tasks"]:
        task_root = Path(task["task_root"])
        for split_name in ("train", "val", "test"):
            payload = torch.load(task_root / "splits" / f"{split_name}.pt", map_location="cpu")
            assert payload["x"].ndim == 2
            assert payload["context"].ndim == 2
            assert payload["y"].ndim == 1
