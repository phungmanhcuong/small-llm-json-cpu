#!/usr/bin/env python3
"""Write the practice data: short delivery requests and the JSON answer for each one.

    python3 make_data.py data            # writes data/train.jsonl, data/test_same.jsonl, data/test_new.jsonl

Code writes everything, the messages and the answers. Because the code picks the answer first and then
writes a message that says it, every answer is right by construction (see smalljson/data.py).

Three files:
  train.jsonl      what the model learns from
  test_same.jsonl  new messages built from the same sentence patterns and place names as the training data
  test_new.jsonl   sentence patterns and place names that never appear in the training data

One JSON object per line: {"message": "...", "answer": {...}}.
"""
import argparse
from pathlib import Path

from smalljson.support.data import DatasetBuilder, JsonlFile


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("out", nargs="?", default="data")
    cli.add_argument("--train", type=int, default=3000)
    cli.add_argument("--test", type=int, default=200, help="rows in each test file")
    cli.add_argument("--seed", type=int, default=20261206)
    cli.add_argument("--train-only", action="store_true", help="write only train.jsonl (keeps the test files)")
    cli.add_argument("--varied-places", type=float, default=0.0, help="share of training rows with a made-up place")
    cli.add_argument("--quarter-to", type=float, default=0.0, help="share of training rows with a 'quarter to' time")
    cli.add_argument("--avoid", nargs="*", default=[], help="files whose messages must not appear in training")
    options = cli.parse_args()
    if options.train_only and not options.avoid:
        cli.error("--train-only needs --avoid with the test files, so no test message can reach training")

    avoid = [message for path in options.avoid for message in JsonlFile(path).messages()]  # never train on a test
    builder = DatasetBuilder(options.seed, avoid)
    files = builder.make_files(options.train, options.test, options.varied_places, options.quarter_to,
                               options.train_only)
    for name, examples in files.items():
        JsonlFile(Path(options.out) / f"{name}.jsonl").write(examples)
        print(f"{Path(options.out) / name}.jsonl: {len(examples)} rows")


if __name__ == "__main__":
    main()
