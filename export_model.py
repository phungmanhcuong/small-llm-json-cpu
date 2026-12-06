#!/usr/bin/env python3
"""Pack a trained model for the GitHub release: half-size weights, tokenizer, training record.

    python3 export_model.py model_r3 small-llm-json-model

The weights are saved in bfloat16 (16-bit), which halves the download. try_model.py and evaluate.py
load them back as 32-bit numbers. Score the exported folder with evaluate.py afterwards, so the
published numbers belong to the files people download.
"""
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} already exists; nothing was changed")
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    model.to(torch.bfloat16).save_pretrained(out)
    AutoTokenizer.from_pretrained(source).save_pretrained(out)
    shutil.copy(source / "run.json", out / "training_run.json")
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"{out}: {size:.0f} MB")


if __name__ == "__main__":
    main()
