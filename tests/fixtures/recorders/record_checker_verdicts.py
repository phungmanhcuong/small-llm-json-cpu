"""Record the Gemini checker's verdicts before the 0.2 refactor, so the new checker can be compared with the old one.

Run at commit 3d857d9, where the old checker (gemini_data.problems) still exists, from the repo root:

    python tests/fixtures/recorders/record_checker_verdicts.py tests/fixtures/checker_verdicts.json
"""
import json
import random
import sys
from pathlib import Path

from gemini_data import problems

rows = [json.loads(line) for name in ("gemini_train", "gemini_test")
        for line in Path(f"gemini/{name}.jsonl").read_text().splitlines()]
others = [row["answer"] for row in rows]
random.Random(7).shuffle(others)  # each message gets another message's answer (one gets its own back by chance)
verdicts = {"own": [problems(row["message"], row["answer"]) for row in rows],
            "wrong_pair": [problems(row["message"], answer) for row, answer in zip(rows, others)],
            "wrong_answers": others}
Path(sys.argv[1]).write_text(json.dumps(verdicts))
print("own answers kept:", sum(not v for v in verdicts["own"]), "| wrong pairs dropped:",
      sum(bool(v) for v in verdicts["wrong_pair"]))
