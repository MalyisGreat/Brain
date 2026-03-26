from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from language_benchmark.language_tasks import TASK_SPECS, prepare_language_suite


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_prepare_language_suite(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_jsonl(
        corpus_dir / "dialogues.jsonl",
        [
            {
                "id": "dlg_1",
                "genre": "dialogue",
                "topic": "planning",
                "title": "Lunch Plan",
                "context": ["Ava: Are you free at noon?", "Ben: I can make time."],
                "target": "Ava: Great, let's meet at the cafe by the library.",
                "hard_negatives": ["Ava: I already sent the package yesterday.", "Ava: The engine oil needs to cool down first."],
                "notes": {"style": "casual", "skills": ["planning"], "entities": ["Ava", "Ben"]},
            }
        ],
    )
    _write_jsonl(
        corpus_dir / "facts.jsonl",
        [
            {
                "id": "fact_1",
                "genre": "fact",
                "topic": "astronomy",
                "passage": "Mars is the fourth planet from the Sun and is known for its iron-rich surface.",
                "claim_true": "Mars is farther from the Sun than Earth.",
                "claim_false": "Mars is the second planet from the Sun.",
                "qa": [{"question": "What gives Mars its reddish color?", "answer": "Iron-rich dust and rock.", "wrong_answer": "Liquid methane oceans."}],
                "notes": {"domain": "science", "skills": ["reading"], "entities": ["Mars"]},
            }
        ],
    )
    _write_jsonl(
        corpus_dir / "procedures.jsonl",
        [
            {
                "id": "proc_1",
                "genre": "procedure",
                "topic": "tea",
                "steps": ["Boil fresh water.", "Warm the teapot."],
                "good_next": "Add tea leaves and pour in the hot water.",
                "bad_next": "Put the teapot in the freezer.",
                "failure_case": "Leave the leaves in cold water for one second and serve immediately.",
                "notes": {"domain": "kitchen", "skills": ["sequencing"], "tools": ["kettle"]},
            }
        ],
    )
    _write_jsonl(
        corpus_dir / "stories.jsonl",
        [
            {
                "id": "story_1",
                "genre": "story",
                "topic": "school",
                "setup": "Mina found a note in her locker right before the debate finals.",
                "continuation_true": "She recognized her coach's handwriting and felt her shoulders relax.",
                "continuation_false": "The moon fell into the gym and canceled physics forever.",
                "characters": ["Mina", "Coach Lee"],
                "notes": {"style": "realistic", "skills": ["coherence"], "entities": ["Mina"]},
            }
        ],
    )
    _write_jsonl(
        corpus_dir / "reasoning.jsonl",
        [
            {
                "id": "reason_1",
                "genre": "reasoning",
                "topic": "schedule",
                "premise": "Noah has a dentist appointment at 3 p.m. and the bus ride takes forty minutes.",
                "question": "If Noah wants to arrive ten minutes early, when should he leave?",
                "answer_true": "He should leave by 2:10 p.m.",
                "answer_false": "He should leave at 3:05 p.m.",
                "reference_span": "he",
                "reference_true": "Noah",
                "reference_false": "the dentist office",
                "notes": {"reasoning_type": "temporal", "skills": ["time"], "entities": ["Noah"]},
            }
        ],
    )
    manifest = prepare_language_suite(tmp_path, max_vocab_size=128, max_seq_len=64)
    assert manifest["suite_name"] == "handwritten_language_suite_v1"
    assert set(task["task"] for task in manifest["tasks"]) == set(TASK_SPECS.keys())
    for task in manifest["tasks"]:
        task_root = Path(task["task_root"])
        for split_name in ("train", "val", "test"):
            payload = torch.load(task_root / "splits" / f"{split_name}.pt", map_location="cpu")
            assert payload["x"].ndim == 2
            assert payload["context"].ndim == 2
            assert payload["y"].ndim == 1
