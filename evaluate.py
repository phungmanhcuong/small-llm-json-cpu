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

# These imports load NumPy, so they must stay below the line above.
from smalljson.support.checkpoint import Checkpoint
from smalljson.support.data import JsonlFile
from smalljson.support.evaluating import output_name, rescore, test_file
from smalljson.support.hub import BASE_MODEL, model_folder


def output_folder(model, before, out=None):
    """Where the answers and the summary go, unless --out says: a trained model's own folder; for the downloaded
    model, results_before with --before (instructions and 2 worked examples) and results_base without, so that
    neither run writes over the other. A --before run never writes into a model folder: it would replace the
    trained model's answers."""
    if out:
        return Path(out)
    if Path(model).is_dir() and not before:
        return Path(model)
    return Path("results_before" if before else "results_base")


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--model", default=BASE_MODEL, help=f"a model folder, or {BASE_MODEL} (downloaded once)")
    cli.add_argument("--before", action="store_true", help="untrained model: add instructions and 2 examples")
    cli.add_argument("--tests", nargs="+", default=[])
    cli.add_argument("--rescore", nargs="+", default=[], help="folders with predictions_*.jsonl to score again")
    cli.add_argument("--train", default="data/train.jsonl", help="where the 2 examples for --before come from")
    cli.add_argument("--out", default=None, help="folder for predictions and the summary (default: the model "
                     "folder; for the downloaded model, results_before with --before and results_base without)")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--threads", type=int, default=smalljson.DEFAULT_THREADS, help="CPU cores for the matrix "
                     "math. The script's first lines already used it, before NumPy loads (see smalljson.use_threads)")
    cli.add_argument("--limit", type=int, default=0, help="test only the first N rows of each file")
    options = cli.parse_args()
    if options.rescore:
        for folder in options.rescore:
            for name, result in rescore(folder).items():
                if isinstance(result, dict):
                    print(f"{folder} {name}: exact {result['exact']:.1%} | valid JSON {result['valid_json']:.0%}")
        return
    if not options.tests:
        cli.error("give --tests (or --rescore)")
    names = [output_name(test, options.limit) for test in options.tests]
    if options.batch < 1 or options.limit < 0 or len(set(names)) < len(names) or {"model", "before"} & set(names):
        cli.error("--batch must be at least 1 and --limit 0 or more, and the --tests files need different names "
                  "(their answers are saved by file name), other than model and before (the summary uses those)")

    checkpoint = Checkpoint(model_folder(options.model))
    model, _ = checkpoint.load()
    shots = JsonlFile(options.train).examples()[:2] if options.before else []  # worked examples: untrained only
    tokenizer = checkpoint.tokenizer()
    out = output_folder(options.model, options.before, options.out)  # a trial run (--limit) gets its own file names
    out.mkdir(parents=True, exist_ok=True)

    summary = {"model": options.model, "before": options.before}
    for test in options.tests:
        name = output_name(test, options.limit)
        result = summary[name] = test_file(model, tokenizer, test, out, shots=shots, batch_size=options.batch,
                                           limit=options.limit)
        fields = "  ".join(f"{k} {v:.0%}" for k, v in result["fields"].items())
        print(f"{name}: exact {result['exact']:.1%} of {result['rows']} | valid JSON "
              f"{result['valid_json']:.0%} | {fields} | {result['seconds']} s", flush=True)
    name = ("summary_before" if options.before else "summary") + (f"_first{options.limit}" if options.limit else "")
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
