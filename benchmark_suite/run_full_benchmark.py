from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.run_suite import _aggregate as _aggregate_rows
from benchmark_suite.run_suite import main

__all__ = ["_aggregate_rows", "main"]


if __name__ == "__main__":
    main()
