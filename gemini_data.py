#!/usr/bin/env python3
"""Messages written by Gemini, with answers picked and checked by code.

    python3 gemini_data.py prompts OUT_DIR --sends 6 --per-send 100
        Picks the answers, then writes one prompt file per send and answers.jsonl.
    python3 gemini_data.py check OUT_DIR REPLY.md ... --train-sends 4
        Reads Gemini's replies, keeps only messages that really say their answer,
        and writes gemini_train.jsonl (from the first sends) and gemini_test.jsonl (from the rest).

Gemini only writes the wording. The answer for each message was chosen by code before Gemini saw it,
and a message is kept only if code can find every fact of its answer in the text (see smalljson/gemini.py).
"""
import argparse
import json
from pathlib import Path

from smalljson.support.data import JsonlFile
from smalljson.support.gemini import GeminiPromptBuilder, GeminiReplies


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("out")
    p.add_argument("--sends", type=int, default=6)
    p.add_argument("--per-send", type=int, default=100)
    p.add_argument("--seed", type=int, default=1206)
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("replies", nargs="+")
    c.add_argument("--train-sends", type=int, default=4)
    c.add_argument("--data", default="data")
    options = cli.parse_args()

    if options.command == "prompts":
        GeminiPromptBuilder(options.seed, options.per_send).write(options.out, options.sends)
        return
    kept, report = GeminiReplies(Path(options.out) / "answers.jsonl").check(options.replies, options.train_sends)
    for split, examples in kept.items():
        JsonlFile(Path(options.data) / f"gemini_{split}.jsonl").write(examples)
        report[f"gemini_{split}"] = len(examples)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
