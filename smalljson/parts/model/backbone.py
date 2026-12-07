"""Backbone: the token embeddings, the layers in order, and a final norm (Hugging Face calls it "model")."""
from typing import NamedTuple

from smalljson.parts.layers import Embedding, Module, ModuleList
from smalljson.parts.model.block import Block
from smalljson.parts.model.rms_norm import RMSNorm
from smalljson.parts.model.rotary_embedding import RotaryEmbedding


class LayerStep(NamedTuple):
    """One step of the model's run: which layer runs, and where it keeps its keys and values. The dense and MoE
    kinds run every layer once. The looped kind adds steps that run a layer again, each with a gate."""
    layer: int  # the layer's number
    cache_entry: int  # its own entry in the key/value cache
    gate: object = None  # looped only: a learned number that starts at 0

    def gated(self, before, after):
        """The numbers after this step. Without a gate: the layer's result. Looped only: before + gate * (after -
        before); with the gate at 0 the numbers stay as they were, and the gate can still learn (the result's
        gradient with respect to the gate is the change, which is not 0)."""
        if self.gate is None:
            return after
        return before + self.gate * (after - before)


class Backbone(Module):
    """Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model". It holds the
    weights; core/model.py runs them.

    It is made from its four parts. Backbone.build(config) makes new ones with random weights; the looped kind
    (looped/model.py) makes a backbone from the parts of a trained one instead."""

    def __init__(self, embed_tokens, layers, norm, rotary):
        self.embed_tokens, self.layers, self.norm, self.rotary = embed_tokens, layers, norm, rotary

    @classmethod
    def build(cls, config):
        """A new backbone of the config's sizes, with random weights (loading a model fills them in later)."""
        return cls(Embedding(config.vocab_size, config.hidden_size),
                   ModuleList(Block(config) for _ in range(config.num_hidden_layers)),
                   RMSNorm(config.hidden_size, config.rms_norm_eps),
                   RotaryEmbedding(config.head_dim, config.rope_theta))

    def steps(self):
        """Every layer once, in order; layer i keeps its keys and values in cache entry i. (The looped kind adds
        its extra steps after these, in kinds/looped/model.py.)"""
        return [LayerStep(number, number) for number in range(len(self.layers))]
