"""Record what the paper's own PyTorch reference computes for a dynamic short convolution, so the NumPy version
(smalljson/parts/layers/functions.py: dyn_conv) can be checked against it.

    python tests/fixtures/recorders/record_dyn_conv.py tests/fixtures/torch_reference/dyn_conv.json

needs PyTorch. The function below is the authors' reference (github.com/OliverSieberling/dynamic-conv1d,
reference.py, MIT licence), in 64-bit numbers. It has no padding rule: every token reaches back over the tokens
of its own row, with zeros before the start, which is what dyn_conv does with reach = the token's position.
Recorded: the inputs, the output, and the gradient of every input for the loss sum(output * upstream).
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F


def lowrank_dynamic_convolution_ref(x, z, U, static_w=None, residual=False):
    B, T, D = x.shape
    R, WD = U.shape
    W = WD // D
    K = (z @ U).view(B, T, W, D)
    if static_w is not None:
        K = K + static_w
    y = torch.zeros_like(x)
    for k in range(W):
        x_shift = F.pad(x, (0, 0, k, 0))[:, :T, :]
        y = y + K[:, :, k, :] * x_shift
    if residual:
        y = y + x
    return y


def main(out_path):
    rng = np.random.default_rng(7)
    shapes = {"x": (2, 6, 5), "z": (2, 6, 3), "mix": (3, 4 * 5), "still": (4, 5), "upstream": (2, 6, 5)}
    values = {name: rng.normal(size=shape) for name, shape in shapes.items()}
    inputs = {name: torch.tensor(values[name], dtype=torch.float64, requires_grad=True)
              for name in ("x", "z", "mix", "still")}
    y = lowrank_dynamic_convolution_ref(inputs["x"], inputs["z"], inputs["mix"], inputs["still"], residual=True)
    (y * torch.tensor(values["upstream"], dtype=torch.float64)).sum().backward()
    record = {"inputs": {name: value.tolist() for name, value in values.items()},
              "output": y.detach().tolist(),
              "grads": {name: tensor.grad.tolist() for name, tensor in inputs.items()},
              "torch": torch.__version__}
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(record, file)
    print(f"wrote {out_path} (PyTorch {torch.__version__})")


if __name__ == "__main__":
    main(sys.argv[1])
