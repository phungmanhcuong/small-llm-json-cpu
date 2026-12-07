"""The three kinds of model, one folder each: dense, looped, mixture of experts."""
from smalljson.parts.kinds.dense import Dense
from smalljson.parts.kinds.kind import ModelKind
from smalljson.parts.kinds.looped import GatedPass, Looped, LoopedBackbone
from smalljson.parts.kinds.moe import ExpertFeedForward, MixtureOfExperts

KINDS = {kind.name: kind for kind in (Dense, Looped, MixtureOfExperts)}

__all__ = ["KINDS", "Dense", "ExpertFeedForward", "GatedPass", "Looped", "LoopedBackbone", "MixtureOfExperts",
           "ModelKind"]
