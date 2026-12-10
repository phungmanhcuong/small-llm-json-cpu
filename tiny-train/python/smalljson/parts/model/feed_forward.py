"""FeedForward: works on each token alone (the "SwiGLU" design)."""

from smalljson.parts.layers import Linear, Module
from smalljson.parts.layers import functions as F


class FeedForward(Module):
    """Works on each token alone: widen (two ways), let one way gate the other, narrow again ("SwiGLU"):

        down_proj(silu(gate_proj(x)) * up_proj(x))

    gate_proj's numbers go through SiLU and then act as dimmers on up_proj's numbers, one by one."""

    def __init__(self, hidden_size, inner_size):
        self.gate_proj = Linear(hidden_size, inner_size)
        self.up_proj = Linear(hidden_size, inner_size)
        self.down_proj = Linear(inner_size, hidden_size)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
