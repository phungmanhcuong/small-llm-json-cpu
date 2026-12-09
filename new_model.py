"""Make a new model with random starting weights, to train it from scratch instead of fine-tuning SmolLM2.

    python3 new_model.py --size tiny --out base_tiny
    python3 make_data.py data_big --train 50000 --train-only    (more messages: a new model must learn the language too)
    python3 train.py --data data_big --model base_tiny --lr 1e-3 --steps 3000 --batch 32 --out model_tiny

The new model uses SmolLM2's tokenizer (the copy in tests/fixtures), so its answers are scored the same way. Sizes:

    tiny     4 layers, 96 numbers per token      about 5 million weights (4.7 million of them: the token table)
    small    6 layers, 256 numbers per token     about 17 million weights
    smollm   SmolLM2-135M's own shape            135 million weights

Every weight table starts at random with spread 0.02, as in Llama-style models (the paper behind the dynconv kind
does the same). The norms start at 1. The weights PyTorch would give a Linear layer are not used: they are made for
loading trained weights over them, and they start a tied output layer with scores that are far too large.
"""
import argparse
from pathlib import Path

import smalljson

if __name__ == "__main__":  # first, before NumPy is imported: it reads the number of threads only then
    smalljson.use_threads(smalljson.threads_option())

# These imports load NumPy, so they must stay below the line above.
from smalljson.parts.kinds import Dense
from smalljson.parts.layers import manual_seed
from smalljson.parts.layers.init import normal
from smalljson.parts.model import LanguageModel, ModelConfig
from smalljson.support.checkpoint import Checkpoint

TOKENIZER = Path(__file__).resolve().parent / "tests" / "fixtures" / "smollm2_tokenizer.json"
SIZES = {
    "tiny": {"hidden_size": 96, "intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4,
             "num_key_value_heads": 2, "head_dim": 24},
    "small": {"hidden_size": 256, "intermediate_size": 768, "num_hidden_layers": 6, "num_attention_heads": 4,
              "num_key_value_heads": 2, "head_dim": 64},
    "smollm": {},  # the defaults of ModelConfig are SmolLM2-135M's
}
SPREAD = 0.02


def new_model(size, seed=0):
    """A model of the given size with random starting weights (the same ones for the same seed)."""
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}; known: {', '.join(SIZES)}")
    manual_seed(seed)
    model = LanguageModel(ModelConfig(**SIZES[size]))
    for _, weight in model.named_parameters():
        if weight.data.ndim == 2:  # the token table and every linear layer; the norms (1 number per column) stay 1
            weight.data[...] = normal(weight.shape, 0.0, SPREAD)
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--size", choices=list(SIZES), default="tiny")
    cli.add_argument("--out", required=True, help="the new model folder")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--tokenizer", default=str(TOKENIZER), help="the tokenizer.json to copy into the folder")
    cli.add_argument("--threads", type=int, default=smalljson.DEFAULT_THREADS)
    options = cli.parse_args()
    model = new_model(options.size, options.seed)
    Checkpoint(options.out).save(model, Dense(), options.tokenizer)
    print(f"new {options.size} model in {options.out}: {model.count_weights():,} weights, random start (seed "
          f"{options.seed})")


if __name__ == "__main__":
    main()
