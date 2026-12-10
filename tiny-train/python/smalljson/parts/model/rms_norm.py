"""RMSNorm: keeps each token's numbers near 1 in size."""
import numpy as np

from smalljson.parts.layers import Module, Parameter
from smalljson.parts.layers import functions as F


class RMSNorm(Module):
    """Divides each token's numbers by their root mean square, then multiplies them by learned weights."""

    def __init__(self, size, eps):
        self.weight = Parameter(np.ones(size))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight, self.eps)
