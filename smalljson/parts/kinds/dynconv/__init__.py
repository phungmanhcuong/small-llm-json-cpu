"""Dynamic short convolutions: after some linear layers, each token mixes in the 3 tokens before it, with weights it
makes for itself (Sieberling, Runwal, Panda, Kim, NeurIPS 2026)."""
from smalljson.parts.kinds.dynconv.model import ConvLinear, DynamicConv, PositionTap

__all__ = ["ConvLinear", "DynamicConv", "PositionTap"]
