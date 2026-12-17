"""CLI entry point for replaying historical data as simulated JSON arrivals."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from streaming.simulator import main  # noqa: E402


if __name__ == "__main__":
    main()
