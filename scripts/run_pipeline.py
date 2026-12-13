"""Run the full research pipeline and write results/ (and figures/).

Usage:
    python scripts/run_pipeline.py            # reuse the cached signals if present
    python scripts/run_pipeline.py --no-cache # rebuild signals from the databases
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-cache", action="store_true", help="rebuild the signal cache")
    args = ap.parse_args()
    pipeline.run_all(use_cache=not args.no_cache)


if __name__ == "__main__":
    main()
