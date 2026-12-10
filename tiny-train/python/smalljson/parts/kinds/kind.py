"""ModelKind: what every kind of model has in common."""


class ModelKind:
    """This folder has one kind, dense: the plain transformer. The full version (smalljson/ at the top of the repo)
    has more (looped, mixture of experts), and each changes the dense model into itself.

    A kind is saved as arch.json, for example {"arch": "dense"}."""

    name = "dense"

    def settings(self):
        return {}

    def to_dict(self):
        return {"arch": self.name, **self.settings()}

    @staticmethod
    def from_dict(values):
        """The kind that an arch.json describes."""
        from smalljson.parts.kinds import (
            KINDS,  # the kinds live in their own folders, which import this file, so look them up here
        )

        values = dict(values)
        name = values.pop("arch")
        if name not in KINDS:
            raise ValueError(f"unknown model kind {name!r}; this folder trains the dense kind only")
        return KINDS[name](**values)
