from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_suite.suite_tasks import materialize_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    suite_manifest = materialize_suite(Path(args.suite_root))
    print(json.dumps(suite_manifest, indent=2))


if __name__ == "__main__":
    main()
