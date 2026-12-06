#!/usr/bin/env python3
"""Test a model: does it turn each test message into exactly the right JSON?

    python3 evaluate.py --model model --tests data/test_same.jsonl data/test_new.jsonl
    python3 evaluate.py --before --tests ...   # the untrained model, with instructions and 2 examples

A message counts as right only if the whole JSON matches: every field, exact value.
The report also gives each field on its own, and how often the output was valid JSON at all.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from architectures import load_model
from common import END, FIELDS, INSTRUCTIONS, MODEL, PROMPT, answer_text, read


def prompts_for(rows, before, shots):
    if not before:
        return [PROMPT.format(message=row["message"]) for row in rows]
    examples = "".join(PROMPT.format(message=s["message"]) + answer_text(s["answer"]) + END + "\n" for s in shots)
    return [INSTRUCTIONS + examples + PROMPT.format(message=row["message"]) for row in rows]


def parse(text):
    """The answer must be one JSON object and nothing else: extra words around it make it invalid."""
    try:
        value = json.loads(text.split(END)[0].strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def same(got, right):
    """Equal value and equal type: in Python 1 == True, but 1 is not a right answer for true."""
    return type(got) is type(right) and got == right


def score(rows, outputs):
    exact, valid, fields = 0, 0, {name: 0 for name in FIELDS}
    for row, output in zip(rows, outputs):
        got = parse(output)
        valid += got is not None
        got = got or {}
        exact += set(got) == set(row["answer"]) and all(same(got[k], v) for k, v in row["answer"].items())
        for name in FIELDS:
            fields[name] += name in got and same(got[name], row["answer"][name])
    n = len(rows)
    return {"rows": n, "exact": exact / n, "valid_json": valid / n, "fields": {k: v / n for k, v in fields.items()}}


def rescore(folder):
    """Score saved predictions again (no model needed), for example after the scoring rule changed."""
    summary = {"rescored_from": str(folder)}
    for path in sorted(Path(folder).glob("predictions_*.jsonl")):
        rows = read(path)
        summary[path.stem.removeprefix("predictions_")] = score(rows, [row["output"] for row in rows])
    (Path(folder) / "summary_strict.json").write_text(json.dumps(summary, indent=1) + "\n")
    for name, result in summary.items():
        if isinstance(result, dict):
            print(f"{folder} {name}: exact {result['exact']:.1%} | valid JSON {result['valid_json']:.0%}")


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--model", default=MODEL)
    cli.add_argument("--before", action="store_true", help="untrained model: add instructions and 2 examples")
    cli.add_argument("--tests", nargs="+", default=[])
    cli.add_argument("--rescore", nargs="+", default=[], help="folders with predictions_*.jsonl to score again")
    cli.add_argument("--train", default="data/train.jsonl", help="where the 2 examples for --before come from")
    cli.add_argument("--out", default=None, help="folder for predictions and the summary (default: the model)")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--limit", type=int, default=0, help="test only the first N rows of each file")
    options = cli.parse_args()
    if options.rescore:
        for folder in options.rescore:
            rescore(folder)
        return
    if not options.tests:
        cli.error("give --tests (or --rescore)")

    torch.set_num_threads(options.threads)
    tokenizer = AutoTokenizer.from_pretrained(options.model)
    tokenizer.padding_side = "left"  # generation continues from the right end of every row
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = END
    model = load_model(options.model)
    end_id = tokenizer.convert_tokens_to_ids(END)
    shots = read(options.train)[:2] if options.before else []  # only the untrained model gets worked examples
    out = Path(options.out or (options.model if Path(options.model).is_dir() else "results_before"))
    out.mkdir(parents=True, exist_ok=True)

    summary = {"model": options.model, "before": options.before}
    for test in options.tests:
        rows = read(test)[:options.limit or None]
        prompts = prompts_for(rows, options.before, shots)
        outputs, started = [], time.monotonic()
        for start in range(0, len(rows), options.batch):
            batch = tokenizer(prompts[start:start + options.batch], return_tensors="pt", padding=True,
                              add_special_tokens=False)
            with torch.no_grad():
                generated = model.generate(**batch, max_new_tokens=72, do_sample=False, eos_token_id=end_id,
                                           pad_token_id=tokenizer.pad_token_id)
            outputs += tokenizer.batch_decode(generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        name = Path(test).stem
        result = score(rows, outputs)
        result["seconds"] = round(time.monotonic() - started, 1)
        summary[name] = result
        with open(out / f"predictions_{name}.jsonl", "w") as stream:
            stream.writelines(json.dumps({"message": row["message"], "answer": row["answer"],
                                         "output": output.split(END)[0].strip()}) + "\n" for row, output in zip(rows, outputs))
        fields = "  ".join(f"{k} {v:.0%}" for k, v in result["fields"].items())
        print(f"{name}: exact {result['exact']:.1%} of {result['rows']} | valid JSON {result['valid_json']:.0%} | "
              f"{fields} | {result['seconds']} s", flush=True)
    (out / ("summary_before.json" if options.before else "summary.json")).write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
