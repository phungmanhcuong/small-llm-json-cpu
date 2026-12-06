"""Three kinds of the same pretrained model: dense, looped and mixture-of-experts (MoE).

dense  the model as it comes: 30 different layers, each run once.
loop   keep all 30 layers, then run the top 15 a second time with the same weights. Each extra pass is scaled by
       a learned gate that starts at 0, so the looped model starts with exactly the dense model's answers and
       learns how much the extra depth should count. (A first design kept every second layer and ran that stack
       twice. It scrambled what the model knew: 0% right after 7 minutes.)
moe    in every second layer, the feed-forward part becomes 4 copies ("experts"), and a small router sends each
       token to 2 of them. The two choices get weights that add up to 1, and the copies start equal, so the MoE
       model starts with exactly the dense model's answers ("sparse upcycling").

A kind is saved as arch.json, for example {"arch": "loop", "loops": 2, "start": 15}.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .model import Backbone


class ModelKind:
    """Turns the dense model into another kind. Each kind overrides only what it needs.

    In each training step the trainer makes one call, training_pass(model, ids, real): the kind runs the model
    on the batch and returns the last layer's numbers and its own extra loss (0 for all kinds but MoE)."""

    name = "dense"

    def settings(self):
        return {}

    def apply(self, model):
        """Change the dense model in place. The dense kind keeps it as it is."""

    def convert(self, model, seed=0):
        """apply(), after seeding PyTorch's random numbers: the MoE router starts random, and the seed makes it
        start the same way every run."""
        torch.manual_seed(seed)
        self.apply(model)

    def training_pass(self, model, ids, real):
        """The last layer's numbers for a training batch, and the kind's extra loss, which training adds to the
        answer loss. real is True where a token is real, not padding; only the MoE kind needs it."""
        return model.hidden_states(ids), torch.zeros(())

    def to_dict(self):
        return {"arch": self.name, **self.settings()}

    @staticmethod
    def from_dict(values):
        values = dict(values)
        name = values.pop("arch")
        if name not in KINDS:
            raise ValueError(f"unknown model kind {name!r}; known: {', '.join(KINDS)}")
        return KINDS[name](**values)


class Dense(ModelKind):
    name = "dense"


class GatedPass(nn.Module):
    """One more pass through an existing layer (the same weights). Its change to the numbers is multiplied by a
    learned gate that starts at 0, so at first the pass changes nothing.

    The pass needs its own entry ("slot") in the key/value cache: layer 20's second run must not overwrite the
    keys and values of its first run. Slots 0 to 29 belong to the first runs, so the extra passes use 30 and up."""

    def __init__(self, layer_index, slot):
        super().__init__()
        self.layer_index = layer_index  # which layer runs again
        self.slot = slot  # its own place in the key/value cache: the first pass of that layer uses another one
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, layer, x, cos, sin, mask=None, cache=None):
        change = layer(x, cos, sin, mask, cache, self.slot) - x  # what this pass would add to the numbers
        # With the gate at 0, the numbers stay exactly as they were. The gate can still learn: the output's
        # gradient with respect to the gate is `change`, which is not 0, so training can move the gate away from 0.
        return x + self.gate * change


class LoopedBackbone(Backbone):
    """The dense backbone, plus extra gated passes through its top layers. It takes over the dense backbone's
    parts, so the layers keep their weights and their names (model.layers.0...). This works because a Backbone
    keeps everything it has in its child parts: embed_tokens, layers, norm and rotary."""

    def __init__(self, dense, passes):
        # Backbone.__init__ would build 30 new layers with random weights. We want the trained ones, so this skips
        # it and takes over every part of the dense backbone instead; the weights keep their names.
        plain = set(vars(dense)) - set(vars(nn.Module()))  # plain attributes, which would not be taken over
        if plain or list(dense.parameters(recurse=False)) or list(dense.buffers(recurse=False)):
            raise ValueError("a Backbone must keep everything it has in its child parts")
        nn.Module.__init__(self)
        for name, part in dense.named_children():
            setattr(self, name, part)
        self.extra_passes = nn.ModuleList(passes)
        self.train(dense.training)  # new parts start in training mode; take the dense backbone's mode instead

    def run_layers(self, x, cos, sin, mask=None, cache=None):
        x = super().run_layers(x, cos, sin, mask, cache)  # every layer once, as in the dense model
        for extra in self.extra_passes:
            x = extra(self.layers[extra.layer_index], x, cos, sin, mask, cache)
        return x


class Looped(ModelKind):
    name = "loop"

    def __init__(self, loops=2, start=None):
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
        passes, slot = [], count  # slots 0..count-1 belong to the first pass
        for _ in range(self.loops - 1):
            for index in range(self.start, count):
                passes.append(GatedPass(index, slot))
                slot += 1
        model.model = LoopedBackbone(model.model, passes)


class ExpertFeedForward(nn.Module):
    """`experts` copies of a feed-forward part, and a router that sends each token to `topk` of them.

    MixtureOfExperts.training_pass uses two attributes: it sets `real` (which tokens are real, not padding)
    before the forward pass and clears it after; it reads `balance_loss` after the pass and clears it."""

    def __init__(self, feed_forward, experts, topk):
        super().__init__()
        self.experts = nn.ModuleList(copy.deepcopy(feed_forward) for _ in range(experts))
        self.router = nn.Linear(feed_forward.gate_proj.in_features, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)  # random, so the tokens spread over the experts
        self.topk = topk
        self.real = None  # set by training: which positions are real tokens (not padding)
        self.balance_loss = None  # the load-balancing loss of the last forward pass
        self.train(feed_forward.training)  # the same mode (training or testing) as the part it replaces

    def forward(self, x):
        """x: (batch, length, hidden size). In training, MixtureOfExperts.training_pass sets `real` first, so no
        padding goes to an expert. Called any other way (for example model(ids) in training mode), every position
        goes to the experts, padding too, and balance_loss stays set until the next forward pass."""
        flat = x.reshape(-1, x.shape[-1])
        self.balance_loss = None  # set again below, by a forward pass in training mode
        if self.real is not None:
            if self.real.numel() != flat.shape[0]:
                raise ValueError("the real-token mask does not fit this batch (was it cleared after training?)")
            out = torch.zeros_like(flat)  # padding goes to no expert: nothing reads it
            out[self.real] = self.route(flat[self.real])
            return out.reshape(x.shape)
        return self.route(flat).reshape(x.shape)

    def route(self, flat):
        """flat: (tokens, hidden size), one row per token. Each token goes to its `topk` best experts, and their
        outputs are mixed with weights that add up to 1."""
        if flat.shape[0] == 0:  # nothing to route (a batch of padding only)
            return flat
        probs = F.softmax(self.router(flat).float(), dim=-1)  # (tokens, experts): each row adds up to 1
        top, chosen = probs.topk(self.topk, dim=-1)  # (tokens, topk): the biggest shares, and which experts
        weights = self.mix_weights(top).to(flat.dtype)  # (tokens, topk)
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            picked = chosen == index  # (tokens, topk): True where this expert was chosen
            rows = picked.any(-1).nonzero(as_tuple=True)[0]  # the tokens sent to this expert
            if rows.numel():  # each expert runs only on the tokens sent to it
                weight = (weights * picked).sum(-1)[rows].unsqueeze(-1)  # (rows, 1): this expert's weight per token
                out.index_add_(0, rows, expert(flat[rows]) * weight)
        if self.training:  # load-balancing loss (Switch Transformer): 1.0 when the experts share the tokens equally,
            # and at most experts / topk (2.0 here) when the router sends every token to the same experts
            share = F.one_hot(chosen, len(self.experts)).float().sum((0, 1)) / (flat.shape[0] * self.topk)  # (experts,)
            self.balance_loss = len(self.experts) * (share * probs.mean(0)).sum()
        return out

    def mix_weights(self, top):
        """The weights for the chosen experts' outputs, from their router shares top: (tokens, topk). They add up
        to 1, so while the experts are identical copies, the mix is exactly the dense output."""
        if self.topk == 1:
            # top / top.sum() would be exactly 1 here, and a constant teaches the router nothing. top / top.detach()
            # is exactly 1 too, but its gradient is 1 / top, not 0, so the router still learns whether the chosen
            # expert helped.
            return top / top.detach()
        return top / top.sum(-1, keepdim=True)


class MixtureOfExperts(ModelKind):
    name = "moe"

    def __init__(self, experts=4, topk=2, every=2):
        if experts < 2 or not 1 <= topk <= experts or every < 1:
            raise ValueError("a mixture of experts needs experts >= 2, topk from 1 to experts, and every >= 1")
        self.experts = experts  # copies of the feed-forward part
        self.topk = topk  # experts per token
        self.every = every  # 2 = every second layer

    def settings(self):
        return {"experts": self.experts, "topk": self.topk, "every": self.every}

    def apply(self, model):
        if self.every > len(model.model.layers):
            raise ValueError(f"every={self.every} would give none of the {len(model.model.layers)} layers experts")
        for index, layer in enumerate(model.model.layers):
            if (index + 1) % self.every == 0:
                layer.mlp = ExpertFeedForward(layer.mlp, self.experts, self.topk)

    @staticmethod
    def expert_parts(model):
        return [module for module in model.modules() if isinstance(module, ExpertFeedForward)]

    def training_pass(self, model, ids, real):
        """Before the pass, each expert part gets the real-token mask, so no padding goes to an expert. The mask
        goes to the parts directly, not through forward(): that way the Backbone and Block code stays the same for
        all three kinds. After the pass, the extra loss is the mean load-balancing loss of the parts."""
        parts = self.expert_parts(model)
        for part in parts:
            part.real = real.reshape(-1).bool()
        try:
            hidden = model.hidden_states(ids)
        finally:  # cleared even after an error, so an old mask can never reach a later pass
            for part in parts:
                part.real = None
        losses = [part.balance_loss for part in parts if part.balance_loss is not None]
        for part in parts:
            part.balance_loss = None  # read once, so it is counted once and its computation graph is let go
        return hidden, torch.stack(losses).mean() if losses else torch.zeros(())


KINDS = {kind.name: kind for kind in (Dense, Looped, MixtureOfExperts)}
