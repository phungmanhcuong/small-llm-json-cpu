"""small-llm-json: teach a small language model one job (turn a delivery request into JSON) on a CPU.

The package is split by idea, one class per job. A short map:

    task.py         Answer, Example          what the job is
    phrasing.py     Phrasebook               how a message can say each part of an answer
    data.py         DatasetBuilder           the practice data (answers first, then messages)
    gemini.py       MessageChecker           messages written by Gemini, checked by code
    tokenizer.py    ByteLevelBPETokenizer    text <-> token numbers
    weights.py      SafetensorsFile          reading and writing weight files
    hub.py          ModelFiles               downloading the pretrained model
    model.py        LanguageModel            the transformer itself
    kinds.py        Dense, Looped, MixtureOfExperts
    checkpoint.py   Checkpoint               saving and loading a model of any kind
    prompt.py       PromptFormat             what the model reads and writes
    training.py     Trainer                  fine-tuning within a time limit
    evaluation.py   Evaluator, StrictScorer  testing a model
    results.py      ResultsTable             the README results table

docs/code-tour.md draws how these fit together.
"""

import warnings

__version__ = "0.2.0"

# PyTorch prints "Failed to initialize NumPy" when NumPy is not installed. This project never uses NumPy
# (dependencies.txt lists PyTorch only), so that warning is only noise. The scripts import smalljson before
# PyTorch loads, so this filter is in place in time.
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")


def use_threads(count):
    """How many CPU cores PyTorch may use."""
    import torch

    torch.set_num_threads(count)
