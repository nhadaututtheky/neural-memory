#!/usr/bin/env python3
"""Run the offline recall benchmark.

Examples:
    python scripts/recall_eval.py
    python scripts/recall_eval.py --check --scale 1000,10000
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neural_memory.eval.recall_eval import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
