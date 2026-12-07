"""The building blocks of a model: Module (a part that holds weights and smaller parts), Parameter (one learned
weight table), Linear, Embedding and ModuleList. They do what PyTorch's torch.nn classes of the same names do.

A model's weight names come from its attribute names, part by part: the attribute `model` of the language model,
its `layers`, the layer number, `self_attn`, `q_proj`, `weight` give "model.layers.0.self_attn.q_proj.weight".
Those are the names in the weight files, so a file made by Hugging Face loads straight into these classes.

A weight can have two names: the tied output layer is the embedding table. So there are two lists. named_weights()
gives every name, a shared weight under each of its names: that is what weight files use. named_parameters() gives
every weight once: that is what the optimizer uses, so that a shared weight moves once per step, not twice.
"""
import numpy as np

from smalljson.math.tensor import Tensor
from smalljson.parts.layers import functions as F
from smalljson.parts.layers.init import normal, uniform


class Parameter(Tensor):
    """A learned weight table: a Tensor whose gradient is wanted. Always 32-bit numbers."""

    def __init__(self, data):
        super().__init__(np.asarray(data, dtype=np.float32), requires_grad=True)


class Module:
    """A part of a model. Its weights (Parameters) and smaller parts (Modules) are simply its attributes, found by
    looking at them; nothing has to be registered. Calling a module runs its forward(). A plain Python list of
    modules is not looked into: its weights would be missing from parameters() and never trained. Use
    ModuleList, as PyTorch does."""

    training = True  # training mode or test mode; the MoE layers make their balance loss only while training

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_children(self):
        """The smaller parts, in the order they were set."""
        return [(name, value) for name, value in vars(self).items() if isinstance(value, Module)]

    def named_own_parameters(self):
        return [(name, value) for name, value in vars(self).items() if isinstance(value, Parameter)]

    def modules(self):
        """This part and every part inside it."""
        found = [self]
        for _, child in self.named_children():
            found += child.modules()
        return found

    def named_weights(self, prefix=""):
        """(full name, Parameter) for every weight, including a weight that two parts share (once per name)."""
        found = [(prefix + name, weight) for name, weight in self.named_own_parameters()]
        for name, child in self.named_children():
            found += child.named_weights(f"{prefix}{name}.")
        return found

    def named_parameters(self):
        """Every weight once. A weight shared by two parts (the tied output layer) is listed once, under its
        first name, as in PyTorch."""
        seen, found = set(), []
        for name, weight in self.named_weights():
            if id(weight) not in seen:
                seen.add(id(weight))
                found.append((name, weight))
        return found

    def parameters(self):
        return [weight for _, weight in self.named_parameters()]

    def count_weights(self):
        """Every weight once: a shared weight (the tied output layer) counts once."""
        return sum(weight.data.size for weight in self.parameters())

    def state_dict(self):
        """{name: numbers} for every weight name, shared weights under each of their names (as in PyTorch)."""
        return {name: weight.data for name, weight in self.named_weights()}

    def load_state_dict(self, weights):
        """Copies the numbers of `weights` ({name: NumPy array}) into the model's own weight tables. Returns two
        lists: (missing, unexpected), the names the model has but `weights` lacks, and the names in `weights` that
        the model does not have. It does not raise an error for them (like PyTorch's strict=False): the caller
        decides. Checkpoint.load refuses weights that do not fit. A shared weight's second name can be in
        `missing` although its numbers were loaded: SmolLM2's file stores the tied output layer only as
        model.embed_tokens.weight, so lm_head.weight is listed, and Checkpoint.load allows for that."""
        own = dict(self.named_weights())
        for name, numbers in weights.items():
            if name in own:
                if own[name].shape != tuple(numbers.shape):
                    raise ValueError(f"{name}: the file has shape {tuple(numbers.shape)}, the model {own[name].shape}")
                own[name].data[...] = numbers
        return sorted(set(own) - set(weights)), sorted(set(weights) - set(own))

    def train(self, on=True):
        """Training mode (on=True) or test mode for this part and every part inside it. Returns the part."""
        for module in self.modules():
            module.training = on
        return self

    def eval(self):
        return self.train(False)


class ModuleList(Module):
    """A list of parts, named 0, 1, 2, ... (model.layers.0, model.layers.1, ...)."""

    def __init__(self, parts=()):
        self.parts = list(parts)

    def named_children(self):
        return [(str(number), part) for number, part in enumerate(self.parts)]

    def __getitem__(self, number):
        return self.parts[number]

    def __iter__(self):
        return iter(self.parts)

    def __len__(self):
        return len(self.parts)

    def append(self, part):
        self.parts.append(part)


class Linear(Module):
    """A weight table from `inputs` numbers to `outputs` numbers: each output is a weighted sum of all the inputs.
    It starts with random weights between -1/sqrt(inputs) and 1/sqrt(inputs), as in PyTorch, unless it is given
    a weight table to share (the tied output layer shares the embedding table). (Llama's tables have no extra
    "bias" numbers, so this one has none either.)"""

    def __init__(self, inputs, outputs, shared_weight=None):
        if shared_weight is not None:
            self.weight = shared_weight
        else:
            bound = 1.0 / np.sqrt(inputs)
            self.weight = Parameter(uniform((outputs, inputs), -bound, bound))

    def forward(self, x):
        return F.linear(x, self.weight)


class Embedding(Module):
    """A table with one row of `width` numbers for each of `count` tokens. It starts random (normal, spread 1)."""

    def __init__(self, count, width):
        self.weight = Parameter(normal((count, width), 0.0, 1.0))

    def forward(self, ids):
        return F.embedding(ids, self.weight)
