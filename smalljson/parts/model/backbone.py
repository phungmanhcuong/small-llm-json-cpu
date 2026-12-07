"""The stack of layers, the key/value cache it fills while writing, and the batch of left-padded prompts."""
import numpy as np

from smalljson.parts.layers import Embedding, Module, ModuleList
from smalljson.parts.layers import functions as F
from smalljson.parts.model.blocks import Block, RMSNorm, RotaryEmbedding


class CacheEntry:
    """The keys and values that one layer pass made for every token so far: (batch, 3, tokens so far, 64) each."""

    def __init__(self):
        self.keys = self.values = None

    def add(self, keys, values):
        """Adds the new tokens' keys and values after the stored ones, and returns them all."""
        if self.keys is not None:
            keys, values = F.cat((self.keys, keys), axis=2), F.cat((self.values, values), axis=2)
        self.keys, self.values = keys, values
        return keys, values

    def length(self):
        return 0 if self.keys is None else self.keys.shape[2]


class KVCache:
    """The keys and values of every token so far. With it, each new token of an answer needs one short step
    through the model, not a run over the whole text again.

    Each layer pass has its own numbered entry. The dense layers use entries 0 to 29, their own layer numbers. A
    model that runs a layer a second time gives that pass an entry of its own (30 and up), so it never overwrites
    the keys and values of the first run (looped/model.py)."""

    def __init__(self):
        self.entries = {}

    def entry(self, number):
        if number not in self.entries:
            self.entries[number] = CacheEntry()
        return self.entries[number]

    def length(self):
        """How many tokens are stored already."""
        return self.entries[0].length() if 0 in self.entries else 0


class Backbone(Module):
    """Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model".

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

    def forward(self, ids, positions, mask=None, cache=None):
        x = self.embed_tokens(ids)
        cos, sin = self.rotary(positions)
        x = self.run_layers(x, cos, sin, mask, cache)
        return self.norm(x)

    def run_layers(self, x, cos, sin, mask=None, cache=None):
        """Every layer once, in order; layer i keeps its keys and values in cache entry i. (The looped kind adds
        its extra passes after these, in looped/model.py.)"""
        for number, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, None if cache is None else cache.entry(number))
        return x


class LeftPaddedBatch:
    """Prompts of different lengths, padded on the left so that every row ends at the same place, where the next
    token goes. (Training pads on the right instead: the padding comes after the text, so the "look back" rule
    already hides it. Here a mask hides it, and nothing ever reads what the padding positions put out.) `real` marks the real tokens; `positions` count only real tokens, so padding does not move them
    (the rotary angles then match those of the prompt alone). Two prompts, [7, 8, 9] and [5, 6], with pad 0:

        ids        [[7, 8, 9], [0, 5, 6]]
        real       [[T, T, T], [F, T, T]]
        positions  [[0, 1, 2], [0, 0, 1]]   (the padding gets 0 too; the mask stops anyone looking at it)

    `positions` always holds the positions of the tokens that go in next: the whole prompt at first, then, after
    each next_step(), one new position per row ([[3], [2]] here)."""

    def __init__(self, prompts, pad_id):
        if not prompts or not all(len(prompt) for prompt in prompts):
            raise ValueError("give at least one prompt, and at least one token in every prompt")
        width = max(map(len, prompts))
        self.ids = np.full((len(prompts), width), pad_id, dtype=np.int64)
        self.real = np.zeros((len(prompts), width), dtype=bool)
        for row, prompt in enumerate(prompts):
            self.ids[row, width - len(prompt):] = prompt
            self.real[row, width - len(prompt):] = True
        self.positions = np.maximum(self.real.cumsum(-1) - 1, 0)

    def first_mask(self):
        """What each token may look at in the first step: True means "may look". Shape (rows, 1, width, width):
        for each row, one line per token; the 1 is there so the same mask works for every attention head. A token
        sees the real tokens up to itself. A padding token sees only itself, because a line with nothing to look
        at would give NaN ("not a number") in the softmax. For one row "pad, A, B":

                   pad    A      B          <- may look at
            pad    True   False  False
            A      False  True   False
            B      False  True   True"""
        width = self.ids.shape[1]
        causal = np.tri(width, dtype=bool)  # (width, width): the past and itself
        to_real = causal & self.real[:, None, :]  # (rows, width, width): ... but only the real tokens of each row
        itself = np.eye(width, dtype=bool)  # (width, width): every token may see itself
        return (to_real | itself)[:, None]  # (rows, 1, width, width): the 1 is for the heads, which share the mask

    def next_step(self):
        """After one new token per row: it is real, and its position is one past the row's last position.
        Returns that position and the mask for the step: shape (rows, 1, 1, tokens so far), True = may look.
        One line per row: the newest token may look at every real token so far, and at itself."""
        self.real = np.concatenate((self.real, np.ones((len(self.real), 1), dtype=bool)), axis=1)
        self.positions = self.positions[:, -1:] + 1
        return self.positions, self.real[:, None, None, :]
