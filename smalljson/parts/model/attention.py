"""Attention: lets each token look at itself and the tokens before it."""

from smalljson.parts.layers import Linear, Module
from smalljson.parts.layers import functions as F
from smalljson.parts.model.rotary_embedding import RotaryEmbedding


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
        # More query heads than key/value heads: attention (parts/layers/functions.py) puts the query heads in groups,
        # one group per key/value head. Without a mask, each token sees itself and the tokens before it.
        out = F.attention(q, k, v, mask)  # (batch, heads, length, head_dim)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim))  # (batch, ..., 576)
