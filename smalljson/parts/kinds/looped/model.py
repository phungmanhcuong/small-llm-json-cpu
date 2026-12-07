"""The looped kind: keep all 30 layers, then run the top 15 a second time with the same weights.

Each extra pass is scaled by a learned gate that starts at 0, so the looped model starts with exactly the dense
model's answers and learns how much the extra depth should count. (A first design kept every second layer and ran
that stack twice. It scrambled what the model knew: 0% right after 7 minutes.)

    GatedPass       one more pass through an existing layer, scaled by its gate
    LoopedBackbone  the dense backbone plus the extra passes
    Looped          the kind: turns a dense model into a looped one
"""
import numpy as np

from smalljson.parts.kinds.kind import ModelKind
from smalljson.parts.layers import Module, ModuleList, Parameter
from smalljson.parts.model import Backbone


class GatedPass(Module):
    """One more pass through an existing layer (the same weights). Its change to the numbers is multiplied by a
    learned gate that starts at 0, so at first the pass changes nothing.

    The pass keeps the layer's number and is handed the layer when it runs. If it kept the layer itself, the
    layer would become a second part of the model, and its weights would be saved twice, under two names.

    It also needs its own entry in the key/value cache: layer 20's second run must not overwrite the keys and
    values of its first run. Entries 0 to 29 belong to the first runs, so the extra passes use 30 and up."""

    def __init__(self, layer_index, cache_entry):
        self.layer_index = layer_index  # which layer runs again
        self.cache_entry = cache_entry  # its own entry in the key/value cache
        self.gate = Parameter(np.zeros(()))

    def forward(self, layer, x, cos, sin, mask=None, cache=None):
        entry = None if cache is None else cache.entry(self.cache_entry)
        change = layer(x, cos, sin, mask, entry) - x  # what this pass would add to the numbers
        # With the gate at 0, the numbers stay exactly as they were. The gate can still learn: the output's
        # gradient with respect to the gate is `change`, which is not 0, so training can move the gate away from 0.
        return x + self.gate * change


class LoopedBackbone(Backbone):
    """The dense backbone, plus extra gated passes through its top layers. It is made from the dense backbone's
    own parts, not new ones, so the layers keep their trained weights and their names (model.layers.0...)."""

    def __init__(self, dense, passes):
        super().__init__(dense.embed_tokens, dense.layers, dense.norm, dense.rotary)
        self.extra_passes = ModuleList(passes)
        self.train(dense.training)  # new parts start in training mode; take the dense backbone's mode instead

    def run_layers(self, x, cos, sin, mask=None, cache=None):
        x = super().run_layers(x, cos, sin, mask, cache)  # every layer once, as in the dense model
        for extra in self.extra_passes:
            x = extra(self.layers[extra.layer_index], x, cos, sin, mask, cache)
        return x


class Looped(ModelKind):
    """All layers once, then the top layers again. start=None means "the top half": apply() works it out for the
    model it changes (15 for 30 layers) and keeps it in self.start, so that to_dict() saves the real number in
    arch.json. The same kind object can then be applied to a model of another depth: it works the half out again."""

    name = "loop"

    def __init__(self, loops=2, start=None):
        if loops < 2 or (start is not None and start < 0):  # the start's upper bound needs the model: apply() checks it
            raise ValueError("a looped model needs loops >= 2 and a start layer of 0 or more")
        self.loops = loops  # how many times the top layers run in total
        self.start = start  # the first layer that runs again; None means the top half, worked out by apply()
        self.top_half = start is None

    def settings(self):
        return {"loops": self.loops, "start": self.start}  # after apply(), the start layer it worked out

    def apply(self, model):
        count = len(model.model.layers)
        if self.top_half:  # worked out for each model, so the same Looped also fits a model of another depth
            self.start = count // 2
        if self.loops < 2 or not 0 <= self.start < count:
            raise ValueError(f"a looped model needs loops >= 2 and a start layer from 0 to {count - 1}")
        passes, entry = [], count  # entries 0..count-1 belong to the first runs
        for _ in range(self.loops - 1):
            for index in range(self.start, count):
                passes.append(GatedPass(index, entry))
                entry += 1
        model.model = LoopedBackbone(model.model, passes)
