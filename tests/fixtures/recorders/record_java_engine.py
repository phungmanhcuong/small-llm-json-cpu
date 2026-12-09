"""Record the Python engine's results, so the Java engine can be checked against them, operation by operation.

    python tests/fixtures/recorders/record_java_engine.py     (from the repo root)

Writes tests/fixtures/java/engine_cases.json. Each case runs one operation of the Python engine in 32-bit numbers on
fixed random inputs, then sends a fixed random gradient back through it (out.backward(upstream)). It records the
inputs, the output, and the gradient of each input. The Python engine's own tests check those gradients against
finite differences, so a Java engine that gives the same numbers is right too.

Also recorded: two AdamW steps and one clipping on fixed numbers (Java must give the same bits), and the rotary
angles' cos and sin.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from smalljson.math import Tensor
from smalljson.parts.layers import Parameter
from smalljson.parts.layers import functions as F
from smalljson.parts.model import (
    LeftPaddedBatch,  # after the line above: needs the repo root
    RotaryEmbedding,
)
from smalljson.parts.training import AdamW, clip_grad_norm

rng = np.random.default_rng(7)


def numbers(*shape, low=None):
    values = rng.standard_normal(shape) if low is None else low + rng.random(shape)
    return values.astype(np.float32)


def case(name, function, inputs, extra=None):
    """Runs function(*tensors) and sends a random gradient back. `extra` holds the case's settings for Java."""
    tensors = [Tensor(value, requires_grad=True) for value in inputs]
    out = function(*tensors)
    out = out[0] if isinstance(out, tuple) else out
    upstream = rng.standard_normal(out.shape).astype(np.float32)
    out.backward(upstream)
    return {"name": name, "inputs": [{"shape": list(v.shape), "data": v.reshape(-1).tolist()} for v in inputs],
            "extra": extra or {}, "output": {"shape": list(out.shape), "data": out.data.reshape(-1).tolist()},
            "upstream": upstream.reshape(-1).tolist(), "grads": [t.grad.reshape(-1).tolist() for t in tensors]}


def main():
    cos, sin = RotaryEmbedding(6, 10000.0).forward(np.array([[0, 1, 2, 3], [5, 0, 1, 2]]))
    batch = LeftPaddedBatch([[1, 2, 3], [4, 5]], pad_id=0)
    first_mask = batch.first_mask()  # (2, 1, 3, 3)
    ids = np.array([[1, 3, 1], [0, 2, 3]])
    cases = [
        case("add", lambda a, b: a + b, [numbers(3, 4), numbers(4)]),
        case("sub", lambda a, b: a - b, [numbers(3, 4), numbers(3, 1)]),
        case("mul", lambda a, b: a * b, [numbers(2, 3, 4), numbers(3, 4)]),
        case("div", lambda a, b: a / b, [numbers(3, 4), numbers(1, 4, low=2.0)]),
        case("scalar", lambda a: -a * 3.0 + 1.0, [numbers(5)]),
        case("gate", lambda g, x: x + g * x, [numbers(), numbers(2, 3)]),  # a shape-() weight times a table
        case("reshape_transpose", lambda a: a.reshape(4, 3).transpose(0, 1), [numbers(2, 6)]),
        case("transpose_4d", lambda a: a.transpose(1, 2), [numbers(2, 3, 4, 2)]),
        case("rows", lambda a: a[np.array([0, 2, 2, 4])], [numbers(5, 3)], {"rows": [0, 2, 2, 4]}),
        case("sum_all", lambda a: a.sum(), [numbers(3, 4)]),
        case("sum_axis1", lambda a: a.sum(axis=1), [numbers(2, 3, 4)]),
        case("sum_last_keep", lambda a: a.sum(axis=-1, keepdims=True), [numbers(2, 3, 4)]),
        case("mean_axis0", lambda a: a.mean(axis=0), [numbers(3, 4)]),
        case("mean_all", lambda a: a.mean(), [numbers(3, 4)]),
        case("linear", lambda x, w: F.linear(x, w), [numbers(2, 3, 5), numbers(4, 5)]),
        case("embedding", lambda t: F.embedding(ids, t), [numbers(5, 4)], {"ids": ids.reshape(-1).tolist(),
                                                                           "ids_shape": list(ids.shape)}),
        case("rms_norm", lambda x, w: F.rms_norm(x, w, 1e-5), [numbers(2, 3, 6), numbers(6)], {"eps": 1e-5}),
        case("silu", F.silu, [numbers(2, 5) * 4]),
        case("softmax", F.softmax, [numbers(3, 5)]),
        case("rotary", lambda x: F.rotary(x, cos, sin), [numbers(2, 3, 4, 6)],
             {"cos": cos.reshape(-1).tolist(), "sin": sin.reshape(-1).tolist()}),
        case("attention", F.attention, [numbers(2, 6, 3, 4), numbers(2, 2, 3, 4), numbers(2, 2, 3, 4)]),
        case("attention_cache", F.attention, [numbers(2, 6, 2, 4), numbers(2, 2, 5, 4), numbers(2, 2, 5, 4)]),
        case("attention_mask", lambda q, k, v: F.attention(q, k, v, first_mask),
             [numbers(2, 6, 3, 4), numbers(2, 2, 3, 4), numbers(2, 2, 3, 4)],
             {"mask": first_mask.reshape(2, -1).tolist()}),
        case("cross_entropy", lambda x: F.cross_entropy(x, np.array([1, 0, 6, 3])), [numbers(4, 7) * 3],
             {"targets": [1, 0, 6, 3]}),
        case("topk", lambda x: F.topk(x, 2), [np.array([[0.1, 0.4, 0.4, 0.1], [3, -1, 2, 2], [0, 0, 0, 0]],
                                                       dtype=np.float32)], {"k": 2}),
        case("index_add", lambda b, v: F.index_add(b, np.array([0, 2, 2]), v), [numbers(5, 3), numbers(3, 3)],
             {"rows": [0, 2, 2]}),
        case("cat", lambda a, b: F.cat((a, b), axis=1), [numbers(2, 1, 3), numbers(2, 2, 3)], {"axis": 1}),
    ]
    # AdamW and clipping on fixed numbers: Java must give exactly these bits. Many numbers and 3 steps, so that a
    # change of the last bit anywhere in the formula shows in some weight.
    weights = [Parameter(numbers(40, 50)), Parameter(numbers(300))]
    optimizer = AdamW(weights, lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    start = [w.data.reshape(-1).tolist() for w in weights]
    grads = [[numbers(*w.shape) for w in weights] for _ in range(3)]
    for step_grads in grads:
        for weight, grad in zip(weights, step_grads):
            weight.grad = grad.copy()
        optimizer.step()
    clip_weights = [Parameter(numbers(4)), Parameter(numbers(2, 3))]
    for weight in clip_weights:
        weight.grad = numbers(*weight.shape) * 3
    clip_before = [w.grad.reshape(-1).tolist() for w in clip_weights]
    length = clip_grad_norm(clip_weights, 1.0)
    # The dynamic convolution last, so the random numbers of every case and step above stay as they were. The second
    # row has a padding token (reach 0) and a short reach in the middle.
    reach = [[0, 1, 2, 3, 4], [0, 0, 1, 1, 2]]
    cases.append(case("dyn_conv", lambda x, z, mix, still: F.dyn_conv(x, z, mix, still, np.array(reach)),
                      [numbers(2, 5, 3), numbers(2, 5, 2), numbers(2, 4 * 3), numbers(4, 3)], {"reach": reach}))
    out = ROOT / "tests" / "fixtures" / "java" / "engine_cases.json"
    out.write_text(json.dumps({
        "cases": cases,
        "adamw": {"lr": 0.01, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1, "start": start,
                  "grads": [[g.reshape(-1).tolist() for g in step] for step in grads],
                  "after": [w.data.reshape(-1).tolist() for w in weights]},
        "clip": {"grads": clip_before, "length": length, "after": [w.grad.reshape(-1).tolist() for w in clip_weights]},
        "rotary": {"head_dim": 6, "theta": 10000.0, "positions": [[0, 1, 2, 3], [5, 0, 1, 2]],
                   "cos": cos.reshape(-1).tolist(), "sin": sin.reshape(-1).tolist()},
    }) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} operations")


if __name__ == "__main__":
    main()
