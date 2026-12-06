"""Mixture of experts: in every second layer, 4 copies of the feed-forward part, and a router picks 2 per token."""
from .model import ExpertFeedForward, MixtureOfExperts

__all__ = ["ExpertFeedForward", "MixtureOfExperts"]
