"""Backbone: the token embeddings, the layers in order, and a final norm (Hugging Face calls it "model")."""
from smalljson.parts.layers import Embedding, Module, ModuleList
from smalljson.parts.model.block import Block
from smalljson.parts.model.rms_norm import RMSNorm
from smalljson.parts.model.rotary_embedding import RotaryEmbedding


class Backbone(Module):
    """Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model". It holds the
    weights; core/model.py runs them.

    It is made from its four parts. Backbone.build(config) makes new ones with random weights."""

    def __init__(self, embed_tokens, layers, norm, rotary):
        self.embed_tokens, self.layers, self.norm, self.rotary = embed_tokens, layers, norm, rotary

    @classmethod
    def build(cls, config):
        """A new backbone of the config's sizes, with random weights (loading a model fills them in later)."""
        return cls(Embedding(config.vocab_size, config.hidden_size),
                   ModuleList(Block(config) for _ in range(config.num_hidden_layers)),
                   RMSNorm(config.hidden_size, config.rms_norm_eps),
                   RotaryEmbedding(config.head_dim, config.rope_theta))
