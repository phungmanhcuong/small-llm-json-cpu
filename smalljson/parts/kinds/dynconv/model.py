"""The dynamic convolution kind ("dynconv"): after some linear layers, each token mixes in the tokens just before it,
with weights it makes for itself.

From the paper "Dynamic Short Convolutions Improve Transformers" (Sieberling, Runwal, Panda, Kim, NeurIPS 2026):

    y = x + sum over k = 0 .. 3 of (made weights + still weights)[k] * (x of the token k places back)

where x is the linear layer's output, and the made weights come from the layer's input through two small tables
(input -> 16 numbers -> 4 x width). The paper puts this after the query, key and value layers ("qkv"), or after
every linear layer ("all"); both are here.

One change from the paper, on purpose: the paper starts the still weights at random. This model starts from a
trained SmolLM2, so both the second table and the still weights start at 0: the layer adds nothing at first, and
the model starts with exactly the dense model's answers. Training then grows the mixing where it helps.

    PositionTap   records each token's position on its way through the model (the rotary step gets it anyway)
    ConvLinear    a linear layer with a dynamic convolution after it
    DynamicConv   the kind: turns the chosen linear layers of a dense model into ConvLinear ones
"""
import numpy as np

from smalljson.math import Tensor
from smalljson.parts.kinds.kind import ModelKind
from smalljson.parts.layers import Module, Parameter
from smalljson.parts.layers import functions as F
from smalljson.parts.layers.init import normal

QKV = ("q_proj", "k_proj", "v_proj")
FEED_FORWARD = ("gate_proj", "up_proj", "down_proj")


class Positions:
    """What the convolutions of one model share: the positions of the tokens of the current run. A plain object,
    not a Module, so it holds no weights and is not saved."""

    def __init__(self):
        self.now = None


class PositionTap(Module):
    """Stands in for the rotary step: works it out as before, and records the positions it was given. Every run of
    the model gives the rotary step the position of each token (writing counts only real tokens, so padding is at
    position 0). The convolutions use them to never reach back past the start of a text."""

    def __init__(self, rotary, positions):
        self.rotary = rotary
        self.positions = positions
        self.train(rotary.training)  # the same mode (training or testing) as the part it stands in for

    def forward(self, positions):
        self.positions.now = np.asarray(positions)
        return self.rotary(positions)


class ConvLinear(Module):
    """A linear layer, then a dynamic convolution of its output. The layer's own weight keeps its name ("weight"),
    so the trained SmolLM2 weights load as before; the convolution adds three tables:

        conv_in     (R, inputs)          the layer's input -> R numbers per token (spread 0.02 at first)
        conv_mix    (R, width * outputs) R numbers -> the token's own mixing weights (0 at first)
        conv_still  (width, outputs)     mixing weights that every token uses (0 at first)

    When writing, the model reads the prompt, then one new token at a time; the layer keeps the outputs of the last
    width - 1 tokens so the new tokens can mix them in (the same answer as running the whole text). It keeps them
    on itself, between runs: a run that goes on from earlier tokens (its first token is past position 0) uses them,
    any other run starts afresh. So write() works as before; calling the layers by hand is not supported."""

    def __init__(self, linear, positions, rank, width, dynamic=True):
        self.weight = linear.weight
        outputs, inputs = linear.weight.shape
        if dynamic:
            self.conv_in = Parameter(normal((rank, inputs), 0.0, 0.02))
            self.conv_mix = Parameter(np.zeros((rank, width * outputs), dtype=np.float32))
        self.conv_still = Parameter(np.zeros((width, outputs), dtype=np.float32))
        self.dynamic = dynamic
        self.width = width
        self.positions = positions
        self.kept = None  # outputs of the last width - 1 tokens, for writing one token at a time
        self.train(linear.training)

    def forward(self, x):
        out = F.linear(x, self.weight)
        if self.dynamic:
            summary, mix = F.linear(x, self.conv_in), self.conv_mix
        else:  # a static convolution: no weights of the token's own (zeros that never learn)
            summary = Tensor(np.zeros((*out.shape[:2], 1), dtype=out.dtype))
            mix = Tensor(np.zeros((1, self.width * out.shape[2]), dtype=out.dtype))
        reach = self.positions.now
        if reach is None or reach.shape != out.shape[:2]:
            raise ValueError("the convolution got no positions for this run (does the model run its rotary step?)")
        earlier = None
        if self.kept is not None and self.kept.shape[0] == out.shape[0] and reach[:, 0].min() > 0:
            # Writing goes on from the tokens before (no row starts at position 0): mix in the kept ones. A run that
            # starts a text (training, or the whole prompt) starts at position 0 and keeps nothing from before.
            earlier = self.kept
        y = F.dyn_conv(out, summary, mix, self.conv_still, reach, earlier)
        joined = out.data if earlier is None else np.concatenate((earlier, out.data), axis=1)
        self.kept = joined[:, -(self.width - 1):].copy()
        return y


class DynamicConv(ModelKind):
    name = "dynconv"

    def __init__(self, where="qkv", rank=16, width=4, dynamic=True):
        if where not in ("qkv", "all") or rank < 1 or width < 2:
            raise ValueError("dynconv needs where 'qkv' or 'all', rank >= 1 and width >= 2")
        self.dynamic = dynamic  # False: a static convolution (the paper's baseline): what does the dynamic part add?
        self.where = where  # qkv: after the query, key and value layers; all: after every linear layer
        self.rank = rank  # numbers per token that make its mixing weights (the paper: 16)
        self.width = width  # how many tokens are mixed: the token and the width - 1 before it (the paper: 4)

    def settings(self):
        return {"where": self.where, "rank": self.rank, "width": self.width, "dynamic": self.dynamic}

    def apply(self, model):
        body = model.model
        positions = Positions()
        body.rotary = PositionTap(body.rotary, positions)
        for layer in body.layers:
            attention_names = QKV + (("o_proj",) if self.where == "all" else ())
            for name in attention_names:
                setattr(layer.self_attn, name,
                        ConvLinear(getattr(layer.self_attn, name), positions, self.rank, self.width, self.dynamic))
            if self.where == "all":
                for name in FEED_FORWARD:
                    setattr(layer.mlp, name,
                            ConvLinear(getattr(layer.mlp, name), positions, self.rank, self.width, self.dynamic))

    @staticmethod
    def conv_parts(model):
        return [module for module in model.modules() if isinstance(module, ConvLinear)]

