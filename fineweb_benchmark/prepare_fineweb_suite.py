from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fineweb_benchmark.fineweb_tasks import prepare_fineweb_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="e:\\DEVNEW\\workspace\\20260323_resonant_moonshot\\fineweb_benchmark")
    parser.add_argument("--max-sources-per-task", type=int, default=180)
    parser.add_argument("--max-vocab-size", type=int, default=4096)
    parser.add_argument("--max-seq-len", type=int, default=192)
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
