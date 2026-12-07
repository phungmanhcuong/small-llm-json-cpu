"""ModelKind: what every kind of model (dense, looped, mixture of experts) has in common."""
import numpy as np

from smalljson.math import Tensor
from smalljson.parts.layers import manual_seed


class ModelKind:
    """Turns the dense model into another kind. Each kind (in its own folder) overrides only what it needs.

    In each training step the trainer makes one call, training_pass(model, ids, real): the kind runs the model on
    the batch and returns the last layer's numbers and its own extra loss (0 for all kinds but MoE).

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

    def training_pass(self, model, ids, real):
        """The last layer's numbers for a training batch, and the kind's extra loss, which training adds to the
        answer loss. real is True where a token is real, not padding: the prompt as well as the answer (the
        labels are what score only the answer). Only the MoE kind needs it.

        Training batches are padded on the right (training.Batcher), so the padding comes after the text and no
        real token ever looks at it. Writing answers pads on the left instead (LeftPaddedBatch), with a mask."""
        return model.hidden_states(ids), Tensor(np.zeros((), dtype=np.float32))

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
