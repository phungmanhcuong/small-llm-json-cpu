#!/usr/bin/env python3
"""Pack a trained model for the GitHub release: half-size weights, tokenizer, training record.

    python3 export_model.py model_r3 small-llm-json-model

The weights are saved in bfloat16 (16-bit), which halves the download. try_model.py and evaluate.py
load them back as 32-bit numbers. Score the exported folder with evaluate.py afterwards, so the
published numbers belong to the files people download.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from architectures import load_model, save_model


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} already exists; nothing was changed")
    arch_file = source / "arch.json"  # models saved before arch.json existed are dense
    arch = json.loads(arch_file.read_text()) if arch_file.exists() else {"arch": "dense"}
    save_model(load_model(source).to(torch.bfloat16), AutoTokenizer.from_pretrained(source), out, arch)
    shutil.copy(source / "run.json", out / "training_run.json")
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"{out}: {size:.0f} MB")


if __name__ == "__main__":
    main()
