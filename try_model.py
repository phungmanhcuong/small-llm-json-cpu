#!/usr/bin/env python3
"""Try the trained model on your own messages.

    python3 try_model.py small-llm-json-dense "Hi, can you pick up 3 boxes from North Gate tomorrow at 5 pm?"
    python3 try_model.py small-llm-json-dense          # then type messages, one per line (Ctrl-D to stop)

Runs on a normal CPU. The model folder is the one you unzip from the GitHub release, or the --out
folder of train.py.
"""
import json
import sys
import time

from smalljson.core.training import FORMAT, answers
from smalljson.support.checkpoint import Checkpoint


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    checkpoint = Checkpoint(sys.argv[1])
    model, _ = checkpoint.load()
    tokenizer = checkpoint.tokenizer()
    messages = sys.argv[2:] or (line.strip() for line in sys.stdin if line.strip())
    for message in messages:
        started = time.monotonic()
        text = answers(model, tokenizer, [FORMAT.prompt(message)], batch_size=1)[0].text
        try:
            shown = json.dumps(json.loads(text), indent=2)
        except json.JSONDecodeError:
            shown = f"(not valid JSON) {text}"
        print(f"> {message}\n{shown}\n({time.monotonic() - started:.1f} s)\n", flush=True)


if __name__ == "__main__":
    main()
