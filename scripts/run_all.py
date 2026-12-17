"""Rebuild every result from the raw file, in order."""

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    ("Clean the data", "preprocess_dataset.py"),
    ("Explore the data", "run_eda.py"),
    ("Train and compare volume models", "train_models.py"),
    ("Compare congestion methods", "train_congestion_classifier.py"),
)


def main() -> None:
    for number, (title, script) in enumerate(STEPS, start=1):
        print(f"\n[{number}/{len(STEPS)}] {title} ({script})", flush=True)
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / script)],
            cwd=PROJECT_ROOT,
        )
        if result.returncode:
            raise SystemExit(f"Stopped: {script} failed.")
        print(f"Done in {time.monotonic() - started:.0f} seconds.", flush=True)
    print("\nAll results are up to date in models/ and reports/.")


if __name__ == "__main__":
    main()
