"""RotaryEmbedding: tells attention where each token is, by turning pairs of numbers (rotary positions)."""
import numpy as np

from smalljson.parts.layers import Module
from smalljson.parts.layers import functions as F


class RotaryEmbedding(Module):
    """Rotary positions (RoPE). Each query and key is cut into pairs of numbers, and each pair is turned by an
    angle that grows with the token's position. Then the score between two tokens depends on how far apart they
    are. Pair i turns at its own speed: theta ** (-2i / head_dim) radians per position.

    Which numbers form a pair? The RoPE paper pairs neighbours (0 with 1, 2 with 3, ...). Llama, and so SmolLM2,
    pairs number i with number i + head_dim/2. Both work; the trained weights expect Llama's way.

    It has no weights: the angles follow from the positions alone."""

    def __init__(self, head_dim, theta):
        self.head_dim, self.theta = head_dim, theta

    def speeds(self):
        """The turning speed of each pair, in 32-bit numbers."""
        steps = np.arange(0, self.head_dim, 2, dtype=np.int64).astype(np.float32)
        return (1.0 / (self.theta ** (steps / self.head_dim))).astype(np.float32)

    def forward(self, positions):
        """positions: (batch, length) whole numbers -> cos and sin of every angle: (batch, length, head_dim)."""
        angles = np.asarray(positions)[..., None].astype(np.float32) * self.speeds()
        angles = np.concatenate((angles, angles), axis=-1)  # the two numbers of a pair sit half a head apart
        return np.cos(angles), np.sin(angles)

    @staticmethod
    def rotate(x, cos, sin):
        """Turn every pair (a, b) by its angle: (a cos - b sin, b cos + a sin). x: (batch, heads, length, 64);
        cos and sin: (batch, length, 64), the same for every head (the rotary function adds the heads axis).

        With 4 numbers x = [a0, a1, b0, b1], the pairs are (a0, b0) and (a1, b1), and swapped = [-b0, -b1, a0, a1].
        So x * cos + swapped * sin = [a0 cos - b0 sin, a1 cos - b1 sin, b0 cos + a0 sin, b1 cos + a1 sin].
        (The rotary function in parts/layers/functions.py does this, and works out its gradient.)"""
        return F.rotary(x, cos, sin)
