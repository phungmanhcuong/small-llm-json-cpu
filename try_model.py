#!/usr/bin/env python3
"""Try the trained model on your own messages.

    python3 try_model.py small-llm-json-model "Hi, can you pick up 3 boxes from North Gate tomorrow at 5 pm?"
    python3 try_model.py small-llm-json-model          # then type messages, one per line (Ctrl-D to stop)

Runs on a normal CPU. The model folder is the one you unzip from the GitHub release, or the --out
folder of train.py.
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import END, PROMPT


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    end_id = tokenizer.convert_tokens_to_ids(END)
    messages = sys.argv[2:] or (line.strip() for line in sys.stdin if line.strip())
    for message in messages:
        started = time.monotonic()
        ids = tokenizer(PROMPT.format(message=message), return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=72, do_sample=False, eos_token_id=end_id,
                                 pad_token_id=end_id)
        text = tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False).split(END)[0].strip()
        try:
            shown = json.dumps(json.loads(text), indent=2)
        except json.JSONDecodeError:
            shown = f"(not valid JSON) {text}"
        print(f"> {message}\n{shown}\n({time.monotonic() - started:.1f} s)\n", flush=True)


if __name__ == "__main__":
    main()
