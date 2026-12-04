#!/usr/bin/env python3
"""Single-GPU SLA benchmark entry point."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation.evaluate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
