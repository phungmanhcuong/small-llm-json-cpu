"""small-llm-json: teach a small language model one job (turn a delivery request into JSON) on a CPU.

Start with the two pages in core/; every other file is one idea, one level down:

    core/model.py     how a language model computes: tokens, the embedding, the layers (attention, then
                      feed-forward), the scores, and writing one token at a time
    core/training.py  how it learns: the loop, one step, the loss, an example as tokens; answers and scoring
    parts/            one file per idea; they compute, and never read or write files
        data/         Answer, Example, PromptFormat      what the job is; what the model reads and writes
        tokenizer/    ByteLevelBPETokenizer              text <-> token numbers
        layers/       Module, Linear, Embedding          weight tables, and the math with its gradients
        model/        Attention, FeedForward, RMSNorm,   the transformer's weights
                      RotaryEmbedding, Block, Backbone,
                      LanguageModel, KVCache
        kinds/        Dense, Looped, MixtureOfExperts    the three kinds, one folder each
        training/     AdamW, Batcher, Batch, schedules,  the pieces of training
                      TrainingSettings, RunLog
        evaluation/   StrictScorer                       an answer counts only if the whole JSON matches
    math/             Tensor                             numbers that remember how to pass gradients back
    support/          Checkpoint, SafetensorsFile,       files: saving and loading models, the download, the
                      ModelFiles, DatasetBuilder,        practice data, the Gemini checker, the results table
                      MessageChecker, ResultsTable
    __init__.py       use_threads, threads_option        how many CPU cores NumPy may use: set on the scripts'
                                                         first lines, before anything imports NumPy

docs/code-tour.md draws how these fit together. NumPy is the only library used.
"""
import argparse
import os
import sys

# This file must not import NumPy, nor any module that does: the scripts import smalljson and call use_threads
# before NumPy loads. tests/test_cli.py checks it.

__version__ = "0.4.0"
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
