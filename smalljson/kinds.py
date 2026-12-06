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


class ModelKind:
    """Turns the dense model into another kind. Each kind overrides only what it needs."""

    name = "dense"

    def settings(self):
        return {}

    def apply(self, model):
        """Change the dense model in place. The dense kind keeps it as it is."""

    def mark_real_tokens(self, model, real):
        """Called before a training step with the mask of real (not padding) tokens, and with None after it."""

    def extra_loss(self, model):
        """A loss that training adds to the answer loss. Only the MoE kind has one."""
        return torch.zeros(())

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
    """One more pass through an existing layer (the same weights), with its own cache slot. Its change to the
    numbers is multiplied by a learned gate that starts at 0, so at first the pass changes nothing."""

    def __init__(self, layer_index, slot):
        super().__init__()
        self.layer_index = layer_index
        self.slot = slot
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, layer, x, cos, sin, mask=None, cache=None):
        return x + self.gate * (layer(x, cos, sin, mask, cache, self.slot) - x)


class Looped(ModelKind):
    name = "loop"

    def __init__(self, loops=2, start=None):
        self.loops = loops  # how many times the top layers run in total
        self.start = start  # the first layer that runs again; None means the top half

    def settings(self):
        return {"loops": self.loops, "start": self.start}

    def apply(self, model):
        backbone = model.model
        count = len(backbone.layers)
        if self.start is None:
            self.start = count // 2
        slot = count  # slots 0..count-1 belong to the first pass
        for _ in range(self.loops - 1):
            for index in range(self.start, count):
                backbone.extra_passes.append(GatedPass(index, slot))
                slot += 1


class ExpertFeedForward(nn.Module):
    """`experts` copies of a feed-forward part, and a router that sends each token to `topk` of them."""

    def __init__(self, feed_forward, experts, topk):
        super().__init__()
        self.experts = nn.ModuleList(copy.deepcopy(feed_forward) for _ in range(experts))
        self.router = nn.Linear(feed_forward.gate_proj.in_features, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)  # random, so the tokens spread over the experts
        self.topk = topk
        self.real = None  # set by training: which positions are real tokens (not padding)
        self.balance = None  # the load-balancing loss of the last forward pass

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        if self.real is not None and self.real.numel() == flat.shape[0]:
            out = torch.zeros_like(flat)  # padding goes to no expert: nothing reads it
            out[self.real] = self.route(flat[self.real])
            return out.reshape(x.shape)
        return self.route(flat).reshape(x.shape)

    def route(self, flat):
        probs = F.softmax(self.router(flat).float(), dim=-1)
        top, chosen = probs.topk(self.topk, dim=-1)
        weights = (top / top.sum(-1, keepdim=True)).to(flat.dtype)  # the chosen experts' weights add up to 1
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            picked = chosen == index
            rows = picked.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel():  # each expert runs only on the tokens sent to it
                weight = (weights * picked).sum(-1)[rows].unsqueeze(-1)
                out.index_add_(0, rows, expert(flat[rows]) * weight)
        # Load-balancing loss (Switch Transformer): smallest when every expert gets an equal share of the tokens.
        share = F.one_hot(chosen, len(self.experts)).float().sum((0, 1)) / (flat.shape[0] * self.topk)
        self.balance = len(self.experts) * (share * probs.mean(0)).sum()
        return out


class MixtureOfExperts(ModelKind):
    name = "moe"

    def __init__(self, experts=4, topk=2, every=2):
        self.experts = experts  # copies of the feed-forward part
        self.topk = topk  # experts per token
        self.every = every  # 2 = every second layer

    def settings(self):
        return {"experts": self.experts, "topk": self.topk, "every": self.every}

    def apply(self, model):
        for index, layer in enumerate(model.model.layers):
            if (index + 1) % self.every == 0:
                layer.mlp = ExpertFeedForward(layer.mlp, self.experts, self.topk)

    @staticmethod
    def expert_parts(model):
        return [module for module in model.modules() if isinstance(module, ExpertFeedForward)]

    def mark_real_tokens(self, model, real):
        for part in self.expert_parts(model):
            part.real = None if real is None else real.reshape(-1).bool()

    def extra_loss(self, model):
        values = [part.balance for part in self.expert_parts(model) if part.balance is not None]
        return torch.stack(values).mean() if values else torch.zeros(())


KINDS = {kind.name: kind for kind in (Dense, Looped, MixtureOfExperts)}
