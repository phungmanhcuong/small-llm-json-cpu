"""ModelKind: what every kind of model (dense, looped, mixture of experts) has in common."""
import numpy as np

from smalljson.math import Tensor
from smalljson.parts.layers import manual_seed


class TrainingPass:
    """One training run of the model, as a kind sees it: nothing to prepare, and no extra loss. The MoE kind has
    its own (kinds/moe/model.py)."""

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def extra_loss(self):
        """The kind's own loss for this run, which training adds to the answer loss: 0 for all kinds but MoE."""
        return Tensor(np.zeros((), dtype=np.float32))


class ModelKind:
    """Turns the dense model into another kind. Each kind (in its own folder) overrides only what it needs.

    In each training step, training wraps the model's run in kind.training_pass(model, real): the MoE kind uses
    it to learn which tokens are real and to hand over its extra loss; the other kinds have nothing to do.

    A kind is saved as arch.json, for example {"arch": "loop", "loops": 2, "start": 15}."""

    name = "dense"

    def settings(self):
        return {}

    def apply(self, model):
        """Change the dense model in place. The dense kind keeps it as it is."""

    def convert(self, model, seed=0):
        """apply(), after resetting the random numbers: the MoE router starts random, and the seed makes it
        start the same way every run."""
        manual_seed(seed)
        self.apply(model)

    def training_pass(self, model, real):
        """What the kind does around one run of the model in training. Training uses it like this:

            with kind.training_pass(model, batch.real) as training_pass:
                hidden = hidden_states(model, batch.ids)
                extra = training_pass.extra_loss()

        real is True where a token is real, not padding: the prompt as well as the answer (the labels are what
        score only the answer). Only the MoE kind needs it, and only MoE has an extra loss."""
        return TrainingPass()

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
            raise ValueError(f"unknown model kind {name!r}; known: {', '.join(KINDS)}")
        return KINDS[name](**values)
