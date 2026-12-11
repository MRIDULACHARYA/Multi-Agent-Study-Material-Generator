"""Standalone launcher script to run the A2A Verification Specialist in a separate OS process."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.a2a_specialist.server import main

if __name__ == "__main__":
    main()
