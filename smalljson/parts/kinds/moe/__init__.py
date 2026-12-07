"""Mixture of experts: in every second layer, 4 copies of the feed-forward part, and a router picks 2 per token."""
from smalljson.parts.kinds.moe.model import ExpertFeedForward, MixtureOfExperts

__all__ = ["ExpertFeedForward", "MixtureOfExperts"]
