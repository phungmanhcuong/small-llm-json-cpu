"""Tensor: a NumPy array that remembers how it was made, so that a loss can send gradients back to it.

Training needs, for every weight, its gradient: how much the loss would change if that weight changed a little.
PyTorch finds gradients with "automatic differentiation". This file does the same in a small way:

    1. Every operation on tensors (add, multiply, matrix multiply, ...) makes a new Tensor that keeps its inputs
       (its "parents") and a small function, pass_back. Given the new tensor's gradient, pass_back returns a
       gradient for each parent: the chain rule, written out once for each operation.
    2. loss.backward() visits every tensor that led to the loss, from the loss back to the weights, and adds up
       the gradients that reach each one. A weight's gradient ends up in weight.grad.

The basic operations (+, -, *, /, @, indexing, reshape, sum, mean) are methods here; the operations a language
model needs (attention, softmax, normalization, ...) are in functions.py.
"""
import contextlib

import numpy as np

_gradients_on = [True]  # a list, so that no_grad() can change it


@contextlib.contextmanager
def no_grad():
    """Inside `with no_grad():` operations keep no parents and no pass_back functions: faster, and less memory.
    Writing answers and testing do not need gradients."""
    before = _gradients_on[0]
    _gradients_on[0] = False
    try:
        yield
    finally:
        _gradients_on[0] = before


def result(data, parents, pass_back):
    """The tensor an operation returns. It remembers its parents and its pass_back function only when a gradient
    is wanted: gradients are on, and at least one parent needs one. pass_back(grad) returns one gradient
    (or None) per parent."""
    out = Tensor(data)
    if _gradients_on[0] and any(parent.requires_grad for parent in parents):
        out.requires_grad, out.parents, out.pass_back = True, parents, pass_back
    return out


def as_tensor(value):
    """A Tensor as it is; a NumPy array (which keeps its type) or a plain number (32-bit) wrapped in a Tensor that
    needs no gradient."""
    return value if isinstance(value, Tensor) else Tensor(value)


def undo_broadcast(grad, shape):
    """NumPy "broadcasts": in x + b with x (8, 576) and b (576,), b is used for all 8 rows. So b's gradient is
    the sum of the gradients of those 8 rows. This sums the gradient back down to the input's own shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def is_basic_index(index):
    """True for slices and single numbers (x[2], x[:, :-1]): such an index never picks the same element twice."""
    parts = index if isinstance(index, tuple) else (index,)
    return all(isinstance(part, (slice, int, type(None), type(Ellipsis))) for part in parts)


class Tensor:
    """An array (`data`), its gradient after a backward pass (`grad`), and how it was made (`parents`,
    `pass_back`). Weights are Tensors with requires_grad=True (see Parameter in layers.py)."""

    def __init__(self, data, requires_grad=False):
        if isinstance(data, (np.ndarray, np.generic)):  # NumPy arrays and NumPy numbers keep their type (a sum
            self.data = np.asarray(data)  # of a 64-bit array is a 64-bit number)
        else:  # plain Python numbers and lists become 32-bit
            self.data = np.asarray(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad = None
        self.parents = ()
        self.pass_back = None  # given this tensor's gradient, returns one gradient (or None) per parent

    # NumPy steps aside for a Tensor: in array * tensor, NumPy would otherwise turn the tensor into an array of
    # little tensors. With this line, Python calls tensor.__rmul__ instead, and the gradient is kept.
    __array_ufunc__ = None

    # ----- looking at a tensor
    shape = property(lambda self: self.data.shape)
    dtype = property(lambda self: self.data.dtype)
    ndim = property(lambda self: self.data.ndim)

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f"Tensor({np.array2string(self.data, precision=4, threshold=20)})"

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data

    def detach(self):
        """The same numbers, as a tensor that remembers nothing: no gradient flows through it."""
        return Tensor(self.data)

    # ----- the backward pass
    def backward(self, grad=None):
        """Sends gradients from this tensor (usually a loss: one number) back to every tensor it came from.
        Each tensor that requires a gradient and was not made by an operation (a weight) collects its gradient
        in .grad, added to any gradient already there. The tensors in between pass their gradient on and keep
        none, as in PyTorch.

        Why the order matters: in w -> a -> loss and w -> b -> loss (w used twice), w must wait until both a and b
        have passed their gradients back; `waiting` adds them up. The reverse of in_order() makes sure of that.
        `waiting` is keyed by id(tensor): Tensors are not usable as dictionary keys, but each has its own id."""
        if not self.requires_grad:
            raise RuntimeError("backward() needs a tensor that leads back to weights; this one was made without "
                               "gradients (inside no_grad(), by detach(), or from plain numbers only)")
        if grad is None:
            if self.data.size != 1:
                raise ValueError("backward() needs a gradient unless the tensor is one number")
            grad = np.ones_like(self.data)
        else:  # a Tensor or a plain number works too, as in PyTorch
            grad = np.asarray(grad.data if isinstance(grad, Tensor) else grad, dtype=self.data.dtype)
            if grad.shape != self.shape:
                raise ValueError(f"the gradient has the shape {grad.shape}, but this tensor has {self.shape}")
        waiting = {id(self): grad}  # gradients that reached a tensor, not yet passed on
        # From the loss back toward the weights. In this order, every use of a tensor has passed its gradient into
        # `waiting` before the tensor passes the total on to its own parents.
        for node in reversed(self.in_order()):
            node_grad = waiting.pop(id(node), None)
            if node_grad is None:
                continue
            if node.pass_back is None:  # a weight or an input (a "leaf" in PyTorch's words): keep its gradient
                # Always in an array of its own. A pass_back can hand one array to two inputs (x + y gives both the
                # gradient it got), and a single number comes back as a plain NumPy number. Clipping changes
                # gradients in place, so a shared array would shrink twice, and a plain number not at all.
                node.grad = np.array(node_grad) if node.grad is None else np.asarray(node.grad + node_grad)
                continue
            for parent, parent_grad in zip(node.parents, node.pass_back(node_grad)):
                if parent_grad is not None and parent.requires_grad:
                    key = id(parent)
                    waiting[key] = parent_grad if key not in waiting else waiting[key] + parent_grad

    def in_order(self):
        """Every tensor that led here and needs a gradient, each one after all the tensors it was made from (an
        order of this kind is called a "topological order"). A loop, not recursion: a 30-layer model makes
        thousands of tensors."""
        # Each tensor goes on the stack twice: (tensor, False) means "visit it: put its parents on the stack", and
        # (tensor, True), met after all its parents, means "its parents are in `order`: add it now".
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, finished = stack.pop()
            if finished:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((parent, False) for parent in node.parents
                         if parent.requires_grad and id(parent) not in seen)
        return order

    # ----- arithmetic; each pass_back function is the derivative of its operation
    def __add__(self, other):
        other = as_tensor(other)
        return result(self.data + other.data, (self, other),
                      lambda g: (undo_broadcast(g, self.shape), undo_broadcast(g, other.shape)))

    __radd__ = __add__

    def __sub__(self, other):
        other = as_tensor(other)
        return result(self.data - other.data, (self, other),
                      lambda g: (undo_broadcast(g, self.shape), undo_broadcast(-g, other.shape)))

    def __rsub__(self, other):
        return as_tensor(other) - self

    def __neg__(self):
        return result(-self.data, (self,), lambda g: (-g,))

    def __mul__(self, other):
        other = as_tensor(other)
        return result(self.data * other.data, (self, other),
                      lambda g: (undo_broadcast(g * other.data, self.shape), undo_broadcast(g * self.data, other.shape)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_tensor(other)
        return result(self.data / other.data, (self, other),
                      lambda g: (undo_broadcast(g / other.data, self.shape),
                                 undo_broadcast(-g * self.data / other.data ** 2, other.shape)))

    def __rtruediv__(self, other):
        return as_tensor(other) / self

    def __rmatmul__(self, other):
        return as_tensor(other) @ self

    def __matmul__(self, other):
        """Matrix multiply of the last two axes (any axes before them are batches). If y = a @ b, then the
        gradient of a is grad @ b's transpose, and the gradient of b is a's transpose @ grad."""
        other = as_tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("@ needs at least 2 axes on both sides")
        return result(self.data @ other.data, (self, other),
                      lambda g: (undo_broadcast(g @ other.data.swapaxes(-1, -2), self.shape),
                                 undo_broadcast(self.data.swapaxes(-1, -2) @ g, other.shape)))

    # ----- shape
    def reshape(self, *shape):
        return result(self.data.reshape(*shape), (self,), lambda g: (g.reshape(self.shape),))

    def transpose(self, first, second):
        """Swaps two axes, for example (batch, length, heads, 64) -> (batch, heads, length, 64)."""
        return result(self.data.swapaxes(first, second), (self,), lambda g: (g.swapaxes(first, second),))

    def __getitem__(self, index):
        """x[1:], x[:, -1], x[rows] (a list of row numbers), x[mask] (True/False for each element): the gradient
        goes back to the elements that were picked; an element picked twice gets both gradients."""
        if isinstance(index, Tensor):
            index = index.data
        elif isinstance(index, tuple):  # a Tensor inside, as in x[rows, 0]
            index = tuple(part.data if isinstance(part, Tensor) else part for part in index)

        def pass_back(g):
            full = np.zeros_like(self.data)
            if is_basic_index(index):
                full[index] = g
            else:
                np.add.at(full, index, g)
            return (full,)
        return result(self.data[index], (self,), pass_back)

    # ----- adding up
    def sum(self, axis=None, keepdims=False):
        def pass_back(g):
            if not keepdims and axis is not None:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape).copy(),)
        return result(self.data.sum(axis=axis, keepdims=keepdims), (self,), pass_back)

    def mean(self, axis=None, keepdims=False):
        count = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) / float(count)
