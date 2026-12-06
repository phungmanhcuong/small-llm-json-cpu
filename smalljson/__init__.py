"""small-llm-json: teach a small language model one job (turn a delivery request into JSON) on a CPU.

The package is split by idea, one class per job. A short map:

    task.py         Answer, Example          what the job is
    phrasing.py     Phrasebook               how a message can say each part of an answer
    data.py         DatasetBuilder           the practice data (answers first, then messages)
    gemini.py       MessageChecker           messages written by Gemini, checked by code
    tokenizer.py    ByteLevelBPETokenizer    text <-> token numbers
    weights.py      SafetensorsFile          reading and writing weight files
    hub.py          ModelFiles               downloading the pretrained model
    engine/         Tensor, Module, AdamW    numbers that remember how to pass gradients back, layers, and the
                                             optimizer: the parts a library like PyTorch gives, written here
    architectures/  LanguageModel            the transformer (in common/), and its three kinds, one folder
                    Dense, Looped,           each: dense/, looped/ and moe/
                    MixtureOfExperts
    checkpoint.py   Checkpoint               saving and loading a model of any kind
    prompt.py       PromptFormat             what the model reads and writes
    training.py     Trainer                  fine-tuning within a time limit
    evaluation.py   Evaluator, StrictScorer  testing a model
    results.py      ResultsTable             the README results table
    __init__.py     use_threads,             how many CPU cores NumPy may use: set on the scripts' first lines,
                    threads_option           before anything imports NumPy

docs/code-tour.md draws how these fit together. NumPy is the only library used.
"""
import argparse
import os
import sys

# This file must not import NumPy, nor any module that does: the scripts import smalljson and call use_threads
# before NumPy loads. tests/test_cli.py checks it.

__version__ = "0.2.0"
DEFAULT_THREADS = 8  # the scripts' --threads when it is not given: the training server has 8 cores

# NumPy hands matrix multiplication to a math library. That library reads its number of threads once, when
# NumPy is first imported, from one of these settings: OpenBLAS (in NumPy's Linux and Windows downloads), Apple's
# Accelerate (in its macOS downloads), Intel's MKL, and OpenMP (used by some builds of the others).
THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def use_threads(count):
    """How many CPU cores NumPy's matrix math may use. It must run before NumPy is imported: after that, the
    number no longer changes. So the scripts call it on their first lines."""
    if count < 1:
        raise ValueError("--threads must be at least 1")
    if "numpy" in sys.modules:
        raise RuntimeError("use_threads must run before NumPy is imported; after that the number no longer changes")
    for setting in THREAD_SETTINGS:
        os.environ[setting] = str(count)


def threads_option(arguments=None, default=DEFAULT_THREADS):
    """The --threads number of the command line. The scripts need it on their first lines, before they read
    their other options, because by then NumPy is imported. (They list --threads again with those options, so
    that --help shows it and the run record keeps it.)"""
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--threads", type=int, default=default)
    count = early.parse_known_args(arguments)[0].threads
    if count < 1:
        early.error("--threads must be at least 1")
    return count
