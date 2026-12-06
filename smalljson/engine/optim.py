"""Moving the weights after a backward pass: gradient clipping and the AdamW optimizer, as PyTorch does them."""
import numpy as np


def clip_grad_norm(weights, max_length):
    """Treats all the gradients together as one long list of numbers. If the list is longer than max_length
    (its length is the square root of the sum of all the squares), every gradient is shrunk by the same factor,
    so the length becomes max_length and the direction stays. Returns the length before shrinking."""
    grads = [weight.grad for weight in weights if weight.grad is not None]
    length = float(np.sqrt(sum(float((grad.astype(np.float64) ** 2).sum()) for grad in grads)))
    factor = max_length / (length + 1e-6)  # the 1e-6 avoids dividing by 0, as in PyTorch
    if factor < 1.0:
        for grad in grads:
            grad *= np.float32(factor)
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
        self.steps = 0

    def zero_grad(self):
        """Forget the gradients of the last step (they would otherwise add up)."""
        for weight in self.weights:
            weight.grad = None

    def step(self):
        self.steps += 1
        beta1, beta2 = self.betas
        step_size = self.lr / (1 - beta1 ** self.steps)
        root_correction = np.sqrt(1 - beta2 ** self.steps)
        for weight, m, v in zip(self.weights, self.m, self.v):
            if weight.grad is None:
                continue
            grad = weight.grad
            if self.weight_decay:
                weight.data *= np.float32(1 - self.lr * self.weight_decay)
            m += (1 - beta1) * (grad - m)  # the same as beta1 * m + (1 - beta1) * grad, the way PyTorch computes it
            v *= beta2
            v += (1 - beta2) * grad * grad
            weight.data -= np.float32(step_size) * m / (np.sqrt(v) / np.float32(root_correction) + np.float32(self.eps))
