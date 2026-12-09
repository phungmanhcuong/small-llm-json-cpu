"""The kinds of model, one folder each: dense, looped, mixture of experts, dynamic convolutions."""
from smalljson.parts.kinds.dense import Dense
from smalljson.parts.kinds.dynconv import ConvLinear, DynamicConv, PositionTap
from smalljson.parts.kinds.kind import ModelKind
from smalljson.parts.kinds.looped import GatedPass, Looped, LoopedBackbone
from smalljson.parts.kinds.moe import ExpertFeedForward, MixtureOfExperts

KINDS = {kind.name: kind for kind in (Dense, Looped, MixtureOfExperts, DynamicConv)}

__all__ = ["KINDS", "ConvLinear", "Dense", "DynamicConv", "ExpertFeedForward", "GatedPass", "Looped",
           "LoopedBackbone", "MixtureOfExperts", "ModelKind", "PositionTap"]
