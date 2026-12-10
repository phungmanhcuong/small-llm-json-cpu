"""The kinds of model, one folder each. This folder has the dense kind only; the full version has more."""
from smalljson.parts.kinds.dense import Dense
from smalljson.parts.kinds.kind import ModelKind

KINDS = {kind.name: kind for kind in (Dense,)}

__all__ = ["KINDS", "Dense", "ModelKind"]
