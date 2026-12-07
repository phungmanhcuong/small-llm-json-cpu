"""Block: the weights of one layer. core/model.py runs it: attention, then the feed-forward part."""

from smalljson.parts.layers import Module
from smalljson.parts.model.attention import Attention
from smalljson.parts.model.feed_forward import FeedForward
from smalljson.parts.model.rms_norm import RMSNorm


class Block(Module):
    """The weights of one layer: attention and a feed-forward part, each with its norm. core/model.py runs them
    (block): each part adds its result to the running numbers. The MoE kind puts its experts in place of mlp."""

    def __init__(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = FeedForward(config.hidden_size, config.intermediate_size)
