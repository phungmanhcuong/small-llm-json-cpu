#!/usr/bin/env python3
"""Test a model: does it turn each test message into exactly the right JSON?

    python3 evaluate.py --model model --tests data/test_same.jsonl data/test_new.jsonl
    python3 evaluate.py --before --tests ...   # the untrained model, with instructions and 2 worked examples
    python3 evaluate.py --rescore runs/r1      # score saved answers again (no model needed)

A message counts as right only if the whole JSON matches: every field, exact value, exact type.
The report also gives each field on its own, and how often the output was valid JSON at all.
"""
import argparse
import json
from pathlib import Path

import smalljson

if __name__ == "__main__":  # first, before NumPy is imported: it reads the number of threads only then
    smalljson.use_threads(smalljson.threads_option())

from smalljson.checkpoint import Checkpoint
from smalljson.data import JsonlFile
from smalljson.evaluation import Evaluator, StrictScorer
from smalljson.hub import BASE_MODEL, model_folder


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--model", default=BASE_MODEL, help=f"a model folder, or {BASE_MODEL} (downloaded once)")
    cli.add_argument("--before", action="store_true", help="untrained model: add instructions and 2 examples")
    cli.add_argument("--tests", nargs="+", default=[])
    cli.add_argument("--rescore", nargs="+", default=[], help="folders with predictions_*.jsonl to score again")
    cli.add_argument("--train", default="data/train.jsonl", help="where the 2 examples for --before come from")
    cli.add_argument("--out", default=None, help="folder for predictions and the summary (default: the model)")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--threads", type=int, default=8, help="CPU cores for the matrix math (set on the "
                     "first lines, see smalljson.use_threads)")
    cli.add_argument("--limit", type=int, default=0, help="test only the first N rows of each file")
    options = cli.parse_args()
    if options.rescore:
        for folder in options.rescore:
            for name, result in StrictScorer().rescore(folder).items():
                if isinstance(result, dict):
                    print(f"{folder} {name}: exact {result['exact']:.1%} | valid JSON {result['valid_json']:.0%}")
        return
    if not options.tests:
        cli.error("give --tests (or --rescore)")

    checkpoint = Checkpoint(model_folder(options.model))
    model, _ = checkpoint.load()
    shots = JsonlFile(options.train).examples()[:2] if options.before else []  # worked examples: untrained only
    evaluator = Evaluator(model, checkpoint.tokenizer(), options.batch, shots=shots)
    out = Path(options.out or (options.model if Path(options.model).is_dir() else "results_before"))
    out.mkdir(parents=True, exist_ok=True)

    summary = {"model": options.model, "before": options.before}
    for test in options.tests:
        name = Evaluator.output_name(test, options.limit)
        result = summary[name] = evaluator.test_file(test, out, options.limit)
        fields = "  ".join(f"{k} {v:.0%}" for k, v in result["fields"].items())
        print(f"{name}: exact {result['exact']:.1%} of {result['rows']} | valid JSON "
              f"{result['valid_json']:.0%} | {fields} | {result['seconds']} s", flush=True)
    name = "summary_before.json" if options.before else "summary.json"
    (out / name).write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
