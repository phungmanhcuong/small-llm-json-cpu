"""The mixture-of-experts (MoE) kind: in every second layer, the feed-forward part becomes 4 copies ("experts"),
and a small router sends each token to 2 of them.

The two choices get weights that add up to 1, and the copies start equal, so the MoE model starts with exactly the
dense model's answers ("sparse upcycling").

    ExpertFeedForward  the experts and the router, in place of one feed-forward part
    MixtureOfExperts   the kind: turns a dense model into an MoE one
"""
import copy

import numpy as np

from smalljson.math import Tensor
from smalljson.parts.kinds.kind import ModelKind
from smalljson.parts.layers import Linear, Module, ModuleList, Parameter
from smalljson.parts.layers import functions as F
from smalljson.parts.layers.init import normal


class ExpertFeedForward(Module):
    """`experts` copies of a feed-forward part, and a router that sends each token to `topk` of them.

    MixtureOfExperts.training_pass uses two attributes: it sets `real` (which tokens are real, not padding)
    before the forward pass and clears it after; it reads `balance_loss` after the pass and clears it."""

    def __init__(self, feed_forward, experts, topk):
        width = feed_forward.gate_proj.weight.shape[1]
        self.experts = ModuleList(copy.deepcopy(feed_forward) for _ in range(experts))
        self.router = Linear(width, experts)
        # Small random weights (spread 0.02, the usual start for a router), not Linear's default: the router's
        # first scores are then close together, so the first picks are spread out over the experts.
        self.router.weight = Parameter(normal((experts, width), 0.0, 0.02))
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
            if self.real.size != flat.shape[0]:
                raise ValueError("the real-token mask does not fit this batch (was it cleared after training?)")
            rows = np.flatnonzero(self.real)  # padding goes to no expert, and stays 0: nothing reads it
            out = F.index_add(Tensor(np.zeros(flat.shape, dtype=flat.dtype)), rows, self.route(flat[rows]))
            return out.reshape(x.shape)
        return self.route(flat).reshape(x.shape)

    def route(self, flat):
        """flat: (tokens, hidden size), one row per token. Each token goes to its `topk` best experts, and their
        outputs are mixed with weights that add up to 1."""
        if flat.shape[0] == 0:  # nothing to route (a batch of padding only)
            return flat
        probs = F.softmax(self.router(flat))  # (tokens, experts): each row adds up to 1
        top, chosen = F.topk(probs, self.topk)  # (tokens, topk): the biggest shares, and which experts
        weights = self.mix_weights(top)  # (tokens, topk)
        out = Tensor(np.zeros(flat.shape, dtype=flat.dtype))
        for index, expert in enumerate(self.experts):
            picked = chosen == index  # (tokens, topk): True where this expert was chosen
            rows = np.flatnonzero(picked.any(-1))  # the tokens sent to this expert
            if rows.size:  # each expert runs only on the tokens sent to it
                weight = (weights * picked).sum(-1)[rows].reshape(-1, 1)  # (rows, 1): this expert's weight per token
                out = F.index_add(out, rows, expert(flat[rows]) * weight)
        if self.training:  # load-balancing loss (Switch Transformer): 1.0 when the experts share the tokens equally,
            # and at most experts / topk (2.0 here) when the router sends every token to the same experts
            counts = np.eye(len(self.experts), dtype=np.float32)[chosen].sum((0, 1))  # choices per expert
            share = counts / np.float32(flat.shape[0] * self.topk)  # (experts,): adds up to 1
            self.balance_loss = (probs.mean(0) * share).sum() * float(len(self.experts))
        return out

    def mix_weights(self, top):
        """The weights for the chosen experts' outputs, from their router shares top: (tokens, topk). They add up
        to 1, so while the experts are identical copies, the mix is exactly the dense output."""
        if self.topk == 1:
            # top / top.sum() would be exactly 1 here, and a constant teaches the router nothing. top / top.detach()
            # is exactly 1 too, but its gradient is 1 / top, not 0, so the router still learns whether the chosen
            # expert helped. (Switch Transformer multiplies by top itself; here that would shrink the copied dense
            # output to top times itself at the start, so the model would no longer give the dense answers.)
            return top / top.detach()
        return top / top.sum(-1, keepdims=True)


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
        all three kinds. After the pass, the extra loss is the mean load-balancing loss of the parts.

        In order: set each part's `real`; run the model, where each part reads `real` and keeps its own balance
        loss; read those losses; clear `real` and the losses (also after an error)."""
        parts = self.expert_parts(model)
        for part in parts:
            part.real = np.asarray(real).reshape(-1).astype(bool)
        try:
            hidden = model.hidden_states(ids)
            losses = [part.balance_loss for part in parts if part.balance_loss is not None]
        finally:  # cleared even after an error: an old mask can never reach a later pass, each loss is read once
            for part in parts:  # (so it is counted once), and its computation graph is let go
                part.real = part.balance_loss = None
        if not losses:
            return hidden, Tensor(np.zeros((), dtype=np.float32))
        total = losses[0]
        for loss in losses[1:]:
            total = total + loss
        return hidden, total / float(len(losses))
