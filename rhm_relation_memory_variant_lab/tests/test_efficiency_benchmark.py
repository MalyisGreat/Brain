from __future__ import annotations

import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rhm_relation_memory_variant_lab.efficiency_benchmark import _efficiency_score


LAB_ROOT = Path(__file__).resolve().parents[1]


def test_efficiency_design_slate_has_twenty_designs() -> None:
    payload = json.loads((LAB_ROOT / "efficiency_design_slate.json").read_text(encoding="utf-8"))
    assert "designs" in payload
    assert len(payload["designs"]) == 20


def test_efficiency_score_increases_with_better_runtime() -> None:
    slow = _efficiency_score(loss_drop=0.2, runtime_sec=20.0, train_tokens=10000, params=1_000_000)
    fast = _efficiency_score(loss_drop=0.2, runtime_sec=10.0, train_tokens=10000, params=1_000_000)
    assert fast["loss_drop_per_sec"] > slow["loss_drop_per_sec"]
    assert fast["loss_drop_per_param_second_proxy"] > slow["loss_drop_per_param_second_proxy"]
