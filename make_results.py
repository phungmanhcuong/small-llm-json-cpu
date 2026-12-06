#!/usr/bin/env python3
"""Build the README results table from the files in runs/, so the table cannot drift from the evidence.

    python3 make_results.py           rewrite the table in README.md
    python3 make_results.py --check   fail if the README table is out of date
"""
import argparse
import sys
from pathlib import Path

from smalljson.results import ResultsTable

ROOT = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    blocks = [ResultsTable(ROOT / "runs", ROOT / "README.md")]
    if options.check:
        stale = [str(block.document.relative_to(ROOT)) for block in blocks if not block.is_current()]
        if stale:
            sys.exit(f"out of date: {', '.join(stale)}; run python3 make_results.py")
        print("README table matches runs/")
        return
    for block in blocks:
        block.write()
    print("README table rebuilt from runs/")


if __name__ == "__main__":
    main()
