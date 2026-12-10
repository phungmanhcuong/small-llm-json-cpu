"""Numbers: tensors that remember how they were made (so gradients can flow back), and 16-bit weights."""
from smalljson.math.tensor import Tensor, no_grad

__all__ = ["Tensor", "no_grad"]
