#!/usr/bin/env python3
"""Compatibility wrapper that forwards to the canonical root entrypoint."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


if __name__ == "__main__":
    runpy.run_path(str(REPO_ROOT / "rock_image_visualizer.py"), run_name="__main__")

