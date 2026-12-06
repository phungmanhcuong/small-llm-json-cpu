"""Moving the weights after a backward pass: gradient clipping and the AdamW optimizer, as PyTorch does them.

NumPy works through math like this (number by number) on one CPU core. So both cut the tables into pieces and
work on several pieces at once, one per thread: NumPy lets other threads run while it works through a big array.
The pieces never overlap, so two threads never write to the same numbers.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PIECE = 1 << 20  # about a million numbers: the most that one piece of work covers


def thread_count():
    """The number of threads that smalljson.use_threads set (the scripts' --threads), or else one per CPU core."""
    return int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)


def pieces(*tables):
    """Cuts same-shaped tables (for example a weight, its gradient, m and v) into matching pieces of whole rows,
    about PIECE numbers each. Slicing rows makes no copies: each piece is a window onto its table. A small table,
    or a single number, stays whole."""
    first = tables[0]
    if first.ndim == 0 or first.size <= PIECE:
        return [tables]
    rows = max(1, first.shape[0] * PIECE // first.size)  # rows per piece
    return [tuple(table[start:start + rows] for table in tables) for start in range(0, first.shape[0], rows)]


def on_all_cores(job, work):
    """Runs job(*piece) for every piece in work, several at once, and returns the results in order."""
    with ThreadPoolExecutor(thread_count()) as pool:
        return list(pool.map(lambda piece: job(*piece), work))


def clip_grad_norm(weights, max_length):
    """Treats all the gradients together as one long list of numbers. If the list is longer than max_length
    (its length is the square root of the sum of all the squares), every gradient is shrunk by the same factor,
    so the length becomes max_length and the direction stays. Returns the length before shrinking. The squares
    are added up as 64-bit numbers, so that adding millions of them loses no precision."""
    work = [piece for weight in weights if weight.grad is not None for piece in pieces(weight.grad)]
    # Two passes: the shrink factor needs the length, and the length needs the squares of every piece first.
    squares = on_all_cores(lambda grad: float(np.square(grad, dtype=np.float64).sum()), work)
    length = float(np.sqrt(sum(squares)))
    factor = max_length / (length + 1e-6)  # the 1e-6 avoids dividing by 0, as in PyTorch
    if factor < 1.0:
        on_all_cores(lambda grad: np.multiply(grad, np.float32(factor), out=grad), work)
    return length


class AdamW:
    """AdamW keeps two running averages for each weight: of its gradient (momentum: steadier steps) and of its
    squared gradient (its typical size: a weight with jumpy gradients takes smaller steps). Each step:

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        weight -= lr * (m / (1 - beta1^step)) / (sqrt(v / (1 - beta2^step)) + eps)

    The divisions by (1 - beta^step) correct the averages for starting at 0. weight_decay pulls every weight a
    little toward 0 before the step (0 in this project)."""

    def __init__(self, weights, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.weights, self.lr, self.betas, self.eps, self.weight_decay = list(weights), lr, betas, eps, weight_decay
        self.m = [np.zeros_like(weight.data) for weight in self.weights]
        self.v = [np.zeros_like(weight.data) for weight in self.weights]
        self.steps = [0] * len(self.weights)  # each weight's own count of steps, as in PyTorch

    def zero_grad(self):
        """Forget the gradients of the last step (they would otherwise add up)."""
        for weight in self.weights:
            weight.grad = None

    def step(self):
        """Moves every weight that has a gradient, piece by piece, on all cores. A weight without a gradient (an
        expert that got no tokens this time) skips the step, and so does its count of steps: as in PyTorch, its
        first real step then gets the corrections of a first step."""
        beta1, beta2 = self.betas
        work = []
        for number, (weight, m, v) in enumerate(zip(self.weights, self.m, self.v)):
            if weight.grad is None:
                continue
            self.steps[number] += 1
            step_size = self.lr / (1 - beta1 ** self.steps[number])
            root_correction = np.sqrt(1 - beta2 ** self.steps[number])  # sqrt(v / c) = sqrt(v) / sqrt(c)
            work += [(*piece, step_size, root_correction) for piece in pieces(weight.data, weight.grad, m, v)]
        on_all_cores(self.update, work)

    def update(self, data, grad, m, v, step_size, root_correction):
        """One piece of the step, worked out in place, in the same order as PyTorch:
            m     = m + (1 - beta1) * (grad - m)
            v     = beta2 * v + (1 - beta2) * grad * grad
            data -= step_size * m / (sqrt(v) / root_correction + eps)
        m + (1 - beta1) * (grad - m) is the same number as beta1 * m + (1 - beta1) * grad, worked out with one array
        less. `scratch` and `move` hold the numbers in between, so no other arrays are made. (np.empty_like makes them
        arrays even for a single number, such as a loop gate; NumPy would otherwise hand back a plain number.)"""
        beta1, beta2 = self.betas
        if self.weight_decay:
            data *= np.float32(1 - self.lr * self.weight_decay)
        scratch, move = np.empty_like(m), np.empty_like(m)
        np.subtract(grad, m, out=scratch)  # the first average, m
        scratch *= np.float32(1 - beta1)
        m += scratch
        np.multiply(grad, np.float32(1 - beta2), out=scratch)  # the second average, v, of the squared gradient
        scratch *= grad
        v *= np.float32(beta2)
        v += scratch
        np.sqrt(v, out=scratch)  # the step
        scratch /= np.float32(root_correction)
        scratch += np.float32(self.eps)  # scratch now holds the bottom of the fraction
        np.multiply(m, np.float32(step_size), out=move)
        move /= scratch
        data -= move
