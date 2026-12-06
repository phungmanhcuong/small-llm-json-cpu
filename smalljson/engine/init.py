"""Random starting weights, from one random number generator that a seed can reset.

The same seed gives the same "random" weights every time, so a run can be repeated exactly. (The numbers differ
from PyTorch's for the same seed: PyTorch uses its own generator.)
"""
import contextlib

import numpy as np

_generator = [np.random.default_rng(0)]
_skipping = [False]


def manual_seed(seed):
    """Restart the random numbers from `seed`."""
    _generator[0] = np.random.default_rng(seed)


@contextlib.contextmanager
def no_random_weights():
    """Inside it, new weight tables start at 0 instead of random. Loading a model uses it: its weights are about
    to be read from a file, so drawing 135 million random numbers first would only waste time."""
    before = _skipping[0]  # so that one inside another does not switch the outer one off when it ends
    _skipping[0] = True
    try:
        yield
    finally:
        _skipping[0] = before


def uniform(shape, low, high):
    """Random 32-bit numbers, spread evenly between low and high."""
    if _skipping[0]:
        return np.zeros(shape, dtype=np.float32)
    return _generator[0].uniform(low, high, size=shape).astype(np.float32)


def normal(shape, mean, spread):
    """Random 32-bit numbers from the bell curve with this mean and spread (standard deviation)."""
    if _skipping[0]:
        return np.zeros(shape, dtype=np.float32)
    return _generator[0].normal(mean, spread, size=shape).astype(np.float32)
