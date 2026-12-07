#!/usr/bin/env python3
"""Build the README results table and the training charts from the files in runs/, so they cannot drift from
the evidence.

    python3 make_results.py           rewrite the table in README.md and lesson 8, and the charts in lesson 5
    python3 make_results.py --check   fail if either is out of date
"""
import argparse
import sys
from pathlib import Path

from smalljson.support.results import ResultsTable, TrainingCharts

ROOT = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    blocks = [ResultsTable(ROOT / "runs", ROOT / "README.md"),
              ResultsTable(ROOT / "runs", ROOT / "docs" / "learn" / "08-experiments.md", checks=True),
              TrainingCharts(ROOT / "runs", ROOT / "docs" / "learn" / "05-training.md")]
    if options.check:
        stale = [str(block.document.relative_to(ROOT)) for block in blocks if not block.is_current()]
        if stale:
            sys.exit(f"out of date: {', '.join(stale)}; run python3 make_results.py")
        print("the results tables (README, lesson 8) and the training charts match runs/")
        return
    for block in blocks:
        block.write()
    print("results tables (README, lesson 8) and training charts rebuilt from runs/")


if __name__ == "__main__":
    main()
