"""The engine: what PyTorch did for this project, written here on top of NumPy.

    tensor.py     Tensor: an array that remembers how it was made, so gradients can flow back (backpropagation)
    functions.py  the operations a language model needs, each with its gradient written out
    layers.py     Module, Parameter, Linear, Embedding, ModuleList: the parts models are made of
    optim.py      AdamW and gradient clipping: moving the weights
    init.py       random starting weights from a seed
    bfloat16.py   16-bit weights, as the release models store them

NumPy does the number crunching (its matrix multiply uses every CPU core); everything else is in these files.
"""
from . import functions
from .init import manual_seed
from .layers import Embedding, Linear, Module, ModuleList, Parameter
from .optim import AdamW, clip_grad_norm
from .tensor import Tensor, no_grad

__all__ = ["AdamW", "Embedding", "Linear", "Module", "ModuleList", "Parameter", "Tensor", "clip_grad_norm",
           "functions", "manual_seed", "no_grad"]
