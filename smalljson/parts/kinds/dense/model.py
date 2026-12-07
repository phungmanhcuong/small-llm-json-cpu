"""The dense kind: the model as it comes. All 30 layers run once each, and every weight is used for every token.

It adds nothing to the shared transformer in ../common/; this file only gives the kind its name."""
from smalljson.parts.kinds.kind import ModelKind


class Dense(ModelKind):
    name = "dense"
