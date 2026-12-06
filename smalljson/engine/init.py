"""Random starting weights, from one random number generator that a seed can reset.

The same seed gives the same "random" weights every time, so a run can be repeated exactly. (The numbers differ
from PyTorch's for the same seed: PyTorch uses its own generator.)
"""
import numpy as np

_generator = [np.random.default_rng(0)]


def manual_seed(seed):
    """Restart the random numbers from `seed`."""
    _generator[0] = np.random.default_rng(seed)


def uniform(shape, low, high):
    """Random 32-bit numbers, spread evenly between low and high."""
    return _generator[0].uniform(low, high, size=shape).astype(np.float32)


def normal(shape, mean, spread):
    """Random 32-bit numbers from the bell curve with this mean and spread (standard deviation)."""
    return _generator[0].normal(mean, spread, size=shape).astype(np.float32)
