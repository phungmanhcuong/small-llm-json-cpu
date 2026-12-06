#!/usr/bin/env python3
"""Build the README results table from the files in runs/, so the table cannot drift from the evidence.

    python3 make_results.py           rewrite the table in README.md
    python3 make_results.py --check   fail if the README table is out of date

runs/<name>/ holds, for each model: run.json (settings, the loss at every step, the training time;
missing for the untrained model), predictions_*.jsonl (every answer to every test message) and
summary_strict.json (the scores, from `evaluate.py --rescore runs/<name>`).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
TESTS = ["test_same", "test_new", "gemini_test"]

# Plain descriptions of the runs, in the order the table shows them. Text only: every number comes from runs/.
NOTES = {
    "before": "the untrained model, with instructions and 2 worked examples in the prompt",
    "r1": "first training run: code-written data",
    "r2": "run 1 plus 400 messages written by Gemini",
    "r3": "code data v2: made-up place names and more \"quarter to\" times",
    "r4": "both fixes: code data v2 plus the Gemini messages",
    "dense_c1": "comparison 1: dense",
    "loop_v1": "comparison 1: first looped design (it failed)",
    "moe_c1": "comparison 1: mixture of experts",
    "dense_c2": "comparison 2 (fixed code): dense",
    "loop_v2": "comparison 2 (fixed code): gated looped design",
    "moe_c2": "comparison 2 (fixed code): mixture of experts",
}


def describe(settings):
    data = {"data": "3,000 code-written", "data_v2": "3,000 code-written v2 (made-up places, more \"quarter to\")"}
    text = data.get(Path(settings["data"]).name, settings["data"])
    if settings.get("extra"):
        text += " + 400 Gemini-written"
    return text


def rows():
    out = []
    folders = [p for p in RUNS.iterdir() if p.is_dir()]  # runs/environment.txt is not a run
    order = list(NOTES)
    for folder in sorted(folders, key=lambda p: (order.index(p.name) if p.name in order else len(order), p.name)):
        scores = json.loads((folder / "summary_strict.json").read_text())
        cells = [f"{100 * scores[t]['exact']:.1f}%" if t in scores else "-" for t in TESTS]
        run_file = folder / "run.json"
        if run_file.exists():
            run = json.loads(run_file.read_text())
            settings = run["settings"]
            arch = settings.get("arch", "dense")
            if arch == "loop":  # two designs: v1 kept every second layer; v2 adds gated passes
                arch = "loop v2 (gated)" if "start" in run.get("arch", {}) else "loop v1 (half the layers x 2)"
            minutes = f"{run['training_seconds'] / 60:.1f} min"
            out.append([folder.name, NOTES.get(folder.name, ""), arch, describe(settings), f"{run['examples_seen']:,}",
                        minutes] + cells)
        else:
            out.append([folder.name, NOTES.get(folder.name, ""), "dense", "nothing", "-", "-"] + cells)
    return out


def table():
    header = ["Run", "What it is", "Kind", "Trained on", "Examples seen", "Training time",
              "Same patterns", "New patterns and places", "Gemini-written"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows()]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    text = README.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{table()}\n{END}{tail}"
    if options.check:
        if new != text:
            sys.exit("README results table is out of date: run python3 make_results.py")
        print("README table matches runs/")
        return
    README.write_text(new)
    print("README table rebuilt from runs/")


if __name__ == "__main__":
    main()
