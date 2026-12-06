"""Three kinds of the same pretrained model, one folder each, built on what they share:

    common/   the Llama transformer itself (SmolLM2's design), and ModelKind, the base of the three kinds
    dense/    the model as it comes: every layer runs once
    looped/   all layers once, then the top half again, through gates that start at 0
    moe/      in every second layer, 4 copies of the feed-forward part; a router picks 2 for each token

The looped and MoE kinds are made from a trained dense model, and they start with exactly its answers.
"""
from .common import LanguageModel, ModelConfig, ModelKind
from .dense import Dense
from .looped import GatedPass, Looped, LoopedBackbone
from .moe import ExpertFeedForward, MixtureOfExperts

KINDS = {kind.name: kind for kind in (Dense, Looped, MixtureOfExperts)}

__all__ = ["KINDS", "Dense", "ExpertFeedForward", "GatedPass", "LanguageModel", "Looped", "LoopedBackbone",
           "MixtureOfExperts", "ModelConfig", "ModelKind"]
