"""The parts of one transformer layer, which every model kind uses:

    RMSNorm          keeps each token's numbers near 1 in size
    RotaryEmbedding  tells attention where each token is (rotary positions)
    Attention        lets each token look at itself and the tokens before it
    FeedForward      works on each token alone (the "SwiGLU" design)
    Block            one layer: attention, then the feed-forward part, each added to the running numbers

Each class only uses classes above it. The shape notes use SmolLM2-135M's sizes: 576 numbers per token, 9 query
heads and 3 key/value heads of 64 numbers each; `length` is the number of tokens in each row.
"""
import numpy as np

from smalljson.parts.layers import Linear, Module, Parameter
from smalljson.parts.layers import functions as F


class RMSNorm(Module):
    """Divides each token's numbers by their root mean square, then multiplies them by learned weights."""

    def __init__(self, size, eps):
        self.weight = Parameter(np.ones(size))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight, self.eps)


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
        cos and sin: (batch, length, 64), the same for every head (the engine adds the heads axis).

        With 4 numbers x = [a0, a1, b0, b1], the pairs are (a0, b0) and (a1, b1), and swapped = [-b0, -b1, a0, a1].
        So x * cos + swapped * sin = [a0 cos - b0 sin, a1 cos - b1 sin, b0 cos + a0 sin, b1 cos + a1 sin].
        (The engine's rotary function does this, and works out its gradient.)"""
        return F.rotary(x, cos, sin)


class Attention(Module):
    """Each token makes a query, a key and a value. A token's output is a mix of the values of the tokens before
    it (and its own), weighted by how well its query matches their keys."""

    def __init__(self, config):
        self.heads, self.kv_heads, self.head_dim = (config.num_attention_heads, config.num_key_value_heads,
                                                    config.head_dim)
        self.q_proj = Linear(config.hidden_size, self.heads * self.head_dim)
        self.k_proj = Linear(config.hidden_size, self.kv_heads * self.head_dim)
        self.v_proj = Linear(config.hidden_size, self.kv_heads * self.head_dim)
        self.o_proj = Linear(self.heads * self.head_dim, config.hidden_size)

    def forward(self, x, cos, sin, mask=None, cache=None):
        """x: (batch, length, 576). cache: this layer's entry of the key/value cache when writing an answer.
        mask: True where a token may look (writing answers passes one that also hides the left padding). Without
        a mask, each token sees itself and every token before it, the cached ones too ("causal")."""
        batch, length, _ = x.shape
        # Shapes (batch, heads, length, head_dim); in SmolLM2, 9 query heads and 3 key/value heads of 64 numbers
        q = self.q_proj(x).reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        # cos and sin are (batch, length, 64): the same angles for every head, so q (9 heads) and k (3) both use them
        q, k = RotaryEmbedding.rotate(q, cos, sin), RotaryEmbedding.rotate(k, cos, sin)
        if cache is not None:  # the keys and values of the earlier tokens, then these
            k, v = cache.add(k, v)
        # More query heads than key/value heads: attention (engine/functions.py) puts the query heads in groups,
        # one group per key/value head. Without a mask, each token sees itself and the tokens before it.
        out = F.attention(q, k, v, mask)  # (batch, heads, length, head_dim)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim))  # (batch, ..., 576)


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


class Block(Module):
    """One layer. Each part adds its result to the running numbers (a "residual" connection)."""

    def __init__(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = FeedForward(config.hidden_size, config.intermediate_size)

    def forward(self, x, cos, sin, mask=None, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))
