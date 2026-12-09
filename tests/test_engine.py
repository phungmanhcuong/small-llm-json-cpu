"""The engine that replaced PyTorch: every gradient must match finite differences, and bfloat16 must round
exactly as PyTorch does.

A finite-difference check: nudge one input number up and down by a tiny step, see how much the result changes,
and divide by the size of the nudge. That is the gradient, measured instead of computed. It is done in 64-bit
numbers, where the two agree to many digits if the backward formula is right.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from smalljson.math import Tensor, no_grad
from smalljson.math.bfloat16 import from_bfloat16, to_bfloat16
from smalljson.parts.layers import Linear, Module, ModuleList, Parameter
from smalljson.parts.layers import functions as F
from smalljson.parts.layers.init import no_random_weights
from smalljson.parts.training import AdamW, clip_grad_norm
from smalljson.parts.training import adamw as optim

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "torch_reference" / "reference.json"
rng = np.random.default_rng(0)


def numbers(*shape):
    return rng.normal(size=shape)


def gradient_check(function, *inputs, step=1e-6):
    """Checks the gradient of every input of function(*inputs) (a Tensor) against finite differences, for the
    loss sum(result * random numbers)."""
    tensors = [Tensor(np.array(value, dtype=np.float64), requires_grad=True) for value in inputs]
    out = function(*tensors)
    upstream = rng.normal(size=out.shape)
    (out * Tensor(upstream)).sum().backward()
    for number, tensor in enumerate(tensors):
        measured = np.zeros_like(tensor.data)
        for place in np.ndindex(tensor.shape):
            kept = tensor.data[place]
            values = []
            for nudge in (step, -step):
                tensor.data[place] = kept + nudge
                with no_grad():
                    values.append((function(*tensors).data * upstream).sum())
            tensor.data[place] = kept
            measured[place] = (values[0] - values[1]) / (2 * step)
        assert tensor.grad is not None, f"input {number} got no gradient"
        assert np.allclose(tensor.grad, measured, rtol=1e-5, atol=1e-8), f"input {number}"


def test_arithmetic_with_broadcasting():
    gradient_check(lambda a, b: a + b, numbers(3, 4), numbers(4))
    gradient_check(lambda a, b: a - b, numbers(3, 4), numbers(3, 1))
    gradient_check(lambda a, b: a * b, numbers(2, 3, 4), numbers(3, 4))
    gradient_check(lambda a, b: a / b, numbers(3, 4), 2.0 + rng.random((1, 4)))
    gradient_check(lambda a: -a * 3.0 + 1.0, numbers(5))


def test_matrix_multiply_shapes_and_sums():
    gradient_check(lambda a, b: a @ b, numbers(2, 3, 4), numbers(4, 5))
    gradient_check(lambda a, b: a @ b, numbers(2, 3, 4), numbers(2, 4, 5))
    gradient_check(lambda a: a.reshape(4, 3).transpose(0, 1), numbers(2, 6))
    gradient_check(lambda a: a.sum(axis=1), numbers(3, 4))
    gradient_check(lambda a: a.mean(axis=0, keepdims=True), numbers(3, 4))
    gradient_check(lambda a: a.sum(), numbers(3, 4))


def test_picking_elements():
    gradient_check(lambda a: a[1:, :-1], numbers(3, 4))
    gradient_check(lambda a: a[:, -1], numbers(2, 3, 4))
    gradient_check(lambda a: a[np.array([0, 2, 2])], numbers(3, 4))  # row 2 twice: both gradients count
    gradient_check(lambda a: a[np.array([[True, False], [True, True]])], numbers(2, 2, 3))


def test_the_layers_operations():
    ids = np.array([[1, 4, 1], [0, 5, 5]])  # repeated tokens
    gradient_check(lambda x, w: F.linear(x, w), numbers(2, 3, 4), numbers(5, 4))
    gradient_check(lambda table: F.embedding(ids, table), numbers(6, 3))
    gradient_check(lambda x, w: F.rms_norm(x, w, 1e-5), numbers(2, 3, 5), numbers(5))
    gradient_check(F.silu, numbers(3, 4) * 4)
    gradient_check(F.softmax, numbers(3, 4))
    cos, sin = np.cos(numbers(1, 3, 4)), np.sin(numbers(1, 3, 4))
    gradient_check(lambda x: F.rotary(x, cos, sin), numbers(1, 2, 3, 4))


@pytest.mark.parametrize("new, total, mask", [(3, 3, None), (2, 5, None), (3, 3, "padding")])
def test_attention(new, total, mask):
    """4 query heads sharing 2 key/value heads; causal, after cached tokens, and with a padding mask."""
    if mask == "padding":
        mask = np.ones((2, 1, new, total), dtype=bool)
        mask[1, 0, :, 0] = False  # row 2: nobody looks at its first token (padding) ...
        mask[1, 0, 0, 0] = True  # ... except that token itself, so no row is empty
    gradient_check(lambda q, k, v: F.attention(q, k, v, mask), numbers(2, 4, new, 4), numbers(2, 2, total, 4),
                   numbers(2, 2, total, 4))


def test_attention_hides_what_the_mask_hides():
    q, k = Tensor(numbers(1, 1, 3, 2)), Tensor(numbers(1, 1, 3, 2))
    out = F.attention(q, k, Tensor(np.array([[[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]]])))
    assert np.allclose(out.data[0, 0, 0], [1.0, 0.0])  # the first token sees only itself


def test_loss_and_expert_operations():
    targets = np.array([2, 0, 5, 2])
    gradient_check(lambda logits: F.cross_entropy(logits, targets), numbers(4, 6))
    gradient_check(lambda x: F.topk(x, 2)[0], numbers(3, 5))
    gradient_check(lambda base, values: F.index_add(base, np.array([0, 2, 2]), values), numbers(5, 3), numbers(3, 3))
    gradient_check(lambda a, b: F.cat((a, b), axis=1), numbers(2, 3), numbers(2, 1))


def test_32_bit_numbers_stay_32_bit():
    """Every operation, given 32-bit numbers, gives 32-bit results and 32-bit gradients. NumPy 2 turns 32-bit
    numbers times a 64-bit NumPy number into 64-bit numbers. That once happened in attention (1 / np.sqrt(d) is a
    64-bit NumPy number), and from there on the whole model quietly ran in 64 bits, more slowly."""
    def small(*shape):
        return numbers(*shape).astype(np.float32)
    angles = small(1, 3, 4)
    cases = {
        "linear": (F.linear, small(2, 3, 4), small(5, 4)),
        "embedding": (lambda table: F.embedding(np.array([[0, 2]]), table), small(3, 4)),
        "rms_norm": (lambda x, w: F.rms_norm(x, w, 1e-5), small(2, 5), small(5)),
        "silu": (F.silu, small(3, 4)),
        "softmax": (F.softmax, small(3, 4)),
        "rotary": (lambda x: F.rotary(x, np.cos(angles), np.sin(angles)), small(1, 2, 3, 4)),
        "attention": (F.attention, small(1, 4, 3, 4), small(1, 2, 3, 4), small(1, 2, 3, 4)),
        "cross_entropy": (lambda logits: F.cross_entropy(logits, np.array([0, 5, 2, 2])), small(4, 6)),
        "topk": (lambda x: F.topk(x, 2)[0], small(3, 5)),
        "index_add": (lambda base, values: F.index_add(base, np.array([0, 2, 2]), values), small(5, 3), small(3, 3)),
        "cat": (lambda a, b: F.cat((a, b), axis=1), small(2, 3), small(2, 1)),
        "arithmetic": (lambda a, b: (a @ b).mean(axis=0) / 3.0 - a.sum() * 2.0, small(3, 4), small(4, 2)),
    }
    for name, (function, *inputs) in cases.items():
        tensors = [Tensor(values, requires_grad=True) for values in inputs]
        out = function(*tensors)
        out.sum().backward()
        assert out.dtype == np.float32, name
        assert all(tensor.grad.dtype == np.float32 for tensor in tensors), name


def test_a_tensor_used_twice_gets_both_gradients_and_detach_stops_them():
    x = Tensor(np.array([2.0, 3.0]), requires_grad=True)
    (x * x + x.detach() * 10.0).sum().backward()
    assert x.grad.tolist() == [4.0, 6.0]  # d(x^2)/dx = 2x; the detached copy adds nothing


def test_no_grad_keeps_nothing():
    x = Tensor(np.ones(3), requires_grad=True)
    with no_grad():
        y = x * 2.0
    assert not y.requires_grad and y.parents == ()


def test_modules_name_their_weights_like_pytorch():
    class Pair(Module):
        def __init__(self):
            self.first = Linear(3, 2)
            self.rest = ModuleList([Linear(2, 2)])
            self.tied = Linear(3, 2)
            self.tied.weight = self.first.weight  # one table under two names

    pair = Pair()
    assert [name for name, _ in pair.named_parameters()] == ["first.weight", "rest.0.weight"]
    assert list(pair.state_dict()) == ["first.weight", "rest.0.weight", "tied.weight"]
    missing, unexpected = pair.load_state_dict({"first.weight": np.ones((2, 3)), "extra": np.ones(1)})
    assert pair.tied.weight.data.tolist() == [[1.0] * 3] * 2  # loading one name fills the shared table
    assert (missing, unexpected) == (["rest.0.weight", "tied.weight"], ["extra"])
    assert not any(module.training for module in pair.eval().modules())


def test_adamw_follows_its_formula_for_two_steps():
    weight = Parameter(np.array([1.0, -2.0]))
    optimizer = AdamW([weight], lr=0.1, betas=(0.9, 0.95))
    m = v = np.zeros(2)
    expected = np.array([1.0, -2.0])
    for step, grad in enumerate((np.array([0.5, -1.0]), np.array([0.2, 3.0])), start=1):
        weight.grad = grad.astype(np.float32)
        optimizer.step()
        m, v = 0.9 * m + 0.1 * grad, 0.95 * v + 0.05 * grad * grad
        expected = expected - 0.1 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.95 ** step)) + 1e-8)
    assert np.allclose(weight.data, expected, rtol=1e-6)


def test_adamw_in_pieces_gives_exactly_the_same_weights(monkeypatch):
    """The AdamW step cuts big tables into pieces of rows, so several threads can work at once. With pieces of
    at most 5 numbers, a 7 x 3 table is cut into 7 pieces of one row; the weights must come out bit for bit the
    same as with the table in one piece."""
    def two_steps():
        weights = [Parameter(np.arange(21.0).reshape(7, 3) / 10), Parameter(np.array(0.5)), Parameter(np.ones(4))]
        optimizer = AdamW(weights, lr=0.01, betas=(0.9, 0.95))
        for step in range(2):
            for number, weight in enumerate(weights):
                weight.grad = np.cos(np.arange(weight.data.size) + 3 * number + step).reshape(weight.shape)
                weight.grad = weight.grad.astype(np.float32)
            optimizer.step()
        return [weight.data.copy() for weight in weights]
    whole = two_steps()
    monkeypatch.setattr(optim, "PIECE", 5)
    assert len(optim.pieces(np.zeros((7, 3)), np.zeros((7, 3)))) == 7
    assert all(np.array_equal(a, b) for a, b in zip(two_steps(), whole))


def test_clipping_in_pieces_gives_the_same_result(monkeypatch):
    """Clipping also works piece by piece. With pieces of at most 5 numbers, the length and the shrunk gradients
    must be the same as with each table in one piece."""
    def clip():
        weights = [Parameter(np.zeros((7, 3))), Parameter(np.zeros(())), Parameter(np.zeros(4))]
        for number, weight in enumerate(weights):
            weight.grad = (np.sin(np.arange(weight.data.size) + number) * 3).reshape(weight.shape).astype(np.float32)
        return clip_grad_norm(weights, 1.0), [weight.grad for weight in weights]
    whole_length, whole = clip()
    monkeypatch.setattr(optim, "PIECE", 5)
    length, grads = clip()
    assert whole_length > 1.0 and np.isclose(length, whole_length, rtol=1e-12)
    assert all(np.array_equal(a, b) for a, b in zip(grads, whole))


def test_clipping_shrinks_all_gradients_by_one_factor():
    a, b = Parameter(np.zeros(2)), Parameter(np.zeros(1))
    a.grad, b.grad = np.array([3.0, 0.0], dtype=np.float32), np.array([4.0], dtype=np.float32)
    assert clip_grad_norm([a, b], 1.0) == 5.0
    assert np.allclose(np.concatenate((a.grad, b.grad)), [0.6, 0.0, 0.8], atol=1e-6)


def test_bfloat16_rounds_exactly_like_pytorch():
    """2,016 numbers (16 special ones and 2,000 random bit patterns: tiny, huge, infinite, not-a-number),
    rounded by PyTorch before the project dropped it."""
    cases = json.loads(REFERENCE.read_text(encoding="utf-8"))["bfloat16"]
    floats = np.array(cases["float32_bits"], dtype=np.uint64).astype(np.uint32).view(np.float32)
    assert to_bfloat16(floats).tolist() == cases["bfloat16_bits"]
    kept = from_bfloat16(np.array(cases["bfloat16_bits"], dtype=np.uint16))
    assert to_bfloat16(kept).tolist() == cases["bfloat16_bits"]  # a bfloat16 number survives the round trip


def test_every_weight_gets_a_gradient_array_of_its_own():
    """Clipping shrinks gradients in place, so each weight needs its own array. Two ways that failed (found while
    making clipping faster): a single number (like a loop gate) got a plain NumPy number, which clipping did not
    shrink at all; and x + y gave both weights the same array, which clipping shrank twice."""
    gate = Parameter(np.array(0.0))
    (gate * Tensor(np.array([3.0, 4.0], dtype=np.float32))).sum().backward()  # its gradient: 3 + 4 = 7
    assert isinstance(gate.grad, np.ndarray)
    assert clip_grad_norm([gate], 1.0) == 7.0 and np.isclose(gate.grad, 1.0)
    a, b = Parameter(np.ones(2)), Parameter(np.ones(2))
    (a + b).sum().backward()
    assert a.grad is not b.grad
    assert clip_grad_norm([a, b], 1.0) == 2.0  # the length of [1, 1, 1, 1]
    assert np.allclose(a.grad, 0.5) and np.allclose(b.grad, 0.5)


def test_each_weight_counts_its_own_adamw_steps():
    """Gemini review of the NumPy version, round 1: one step count for all weights gave a weight that skipped a
    step (an expert that got no tokens) the wrong corrections. PyTorch (2.15) counts each weight's own steps: a
    weight whose first gradient comes at the optimizer's second step goes from 1.0 to 0.9, as on a first step."""
    first, second = Parameter(np.array([1.0])), Parameter(np.array([1.0]))
    optimizer = AdamW([first, second], lr=0.1)
    first.grad, second.grad = np.array([1.0], dtype=np.float32), None
    optimizer.step()
    first.grad, second.grad = None, np.array([1.0], dtype=np.float32)
    optimizer.step()
    assert np.allclose([first.data[0], second.data[0]], [0.9, 0.9], atol=1e-6)


def test_backward_needs_a_tensor_that_leads_to_weights():
    """Gemini review of the NumPy version, round 1: a loss made inside no_grad() has no way back to the weights.
    backward() on it did nothing, without a word, so training would not learn; PyTorch raises an error."""
    weight = Parameter(np.array([2.0]))
    with no_grad():
        loss = (weight * 3.0).sum()
    with pytest.raises(RuntimeError, match="leads back to weights"):
        loss.backward()
    assert weight.grad is None


def test_no_random_weights_inside_another():
    """Gemini review of the NumPy version, round 1: leaving an inner `with no_random_weights():` switched random
    weights back on, although the outer one was still open."""
    with no_random_weights():
        with no_random_weights():
            pass
        assert not Linear(3, 2).weight.data.any()  # still zeros, not random


def test_attention_refuses_a_mask_of_another_shape():
    """Gemini review of the NumPy version, round 1: a (batch, new, total) mask was lined up with the heads instead
    of the rows, which goes wrong without a word when the batch has as many rows as there are key/value heads."""
    q, k = Tensor(numbers(2, 4, 3, 4)), Tensor(numbers(2, 2, 3, 4))
    with pytest.raises(ValueError, match="mask"):
        F.attention(q, k, k, np.ones((2, 3, 3), dtype=bool))


def test_a_tensor_inside_a_tuple_index():
    """Gemini review of the NumPy version, round 2: x[rows] worked with a Tensor of row numbers, but x[rows, 0]
    raised an IndexError."""
    x = Parameter(np.array([[1.0, 2.0], [3.0, 4.0]]))
    picked = x[Tensor(np.array([0, 1])), 0]
    assert picked.data.tolist() == [1.0, 3.0]
    picked.sum().backward()
    assert x.grad.tolist() == [[1.0, 0.0], [1.0, 0.0]]


def test_numpy_on_the_left_of_a_tensor():
    """Gemini review of the NumPy version, round 3: array * tensor gave a NumPy array of little tensors (no
    gradient), and array @ tensor did the same."""
    weight = Parameter(np.array([4.0, 5.0]))
    product = np.array([2.0, 3.0], dtype=np.float32) * weight
    assert isinstance(product, Tensor) and product.data.tolist() == [8.0, 15.0]
    product.sum().backward()
    assert weight.grad.tolist() == [2.0, 3.0]
    assert isinstance(np.ones((2, 2), dtype=np.float32) @ Parameter(np.ones((2, 2))), Tensor)


def test_attention_refuses_a_row_that_sees_nothing():
    """Gemini review of the NumPy version, round 3: a mask row that was all False gave NaN, and the NaN reached
    the key and value gradients of every row."""
    q = Tensor(np.ones((1, 1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="at least"):
        F.attention(q, q, q, np.array([[False, False], [True, True]]))


def test_backward_takes_a_tensor_or_a_plain_number_as_its_gradient():
    """Gemini review of the NumPy version, round 4: backward(Tensor(...)) stored a broken object array as the
    gradient, and backward(2.0) crashed. PyTorch accepts both. A gradient of the wrong shape is refused."""
    x = Parameter(np.array([1.0, 2.0]))
    (x * 3.0).backward(Tensor([1.0, 1.0]))
    assert x.grad.dtype == np.float32 and x.grad.tolist() == [3.0, 3.0]
    single = Parameter(np.array(1.0))
    (single + 3.0).backward(2.0)
    assert single.grad.item() == 2.0
    with pytest.raises(ValueError, match="shape"):
        (x * 3.0).backward(np.ones(3))


def test_cross_entropy_refuses_targets_below_0():
    """Gemini review of the NumPy version, round 5: a target of -100 (not scored) was read by NumPy as a place
    counted from the end, so the loss was quietly wrong. PyTorch skips it; this engine asks for the scored rows."""
    with pytest.raises(ValueError, match="below 0"):
        F.cross_entropy(Tensor(numbers(2, 5)), np.array([1, -100]))


def test_dynamic_convolution_gradients():
    """Every input's gradient against finite differences: with full reach, with a token that may not reach back
    (reach 0 and 1), and with kept earlier tokens (as when writing)."""
    full = np.array([[0, 1, 2, 3, 4]])
    gradient_check(lambda x, z, mix, still: F.dyn_conv(x, z, mix, still, full),
                   numbers(1, 5, 3), numbers(1, 5, 2), numbers(2, 4 * 3), numbers(4, 3))
    cut = np.array([[0, 0, 1, 2, 3], [0, 1, 1, 0, 2]])  # padding and short reach in the middle of rows
    gradient_check(lambda x, z, mix, still: F.dyn_conv(x, z, mix, still, cut),
                   numbers(2, 5, 3), numbers(2, 5, 2), numbers(2, 4 * 3), numbers(4, 3))
    earlier = numbers(1, 3, 3)
    gradient_check(lambda x, z, mix, still: F.dyn_conv(x, z, mix, still, np.array([[3, 4]]), earlier),
                   numbers(1, 2, 3), numbers(1, 2, 2), numbers(2, 4 * 3), numbers(4, 3))


def test_dynamic_convolution_starts_as_nothing_and_never_looks_ahead():
    """With mix and still at 0, the output is the input. A change to a later token changes nothing before it."""
    x, z = numbers(2, 6, 4), numbers(2, 6, 3)
    reach = np.broadcast_to(np.arange(6), (2, 6))
    zero = F.dyn_conv(Tensor(x), Tensor(z), Tensor(np.zeros((3, 4 * 4))), Tensor(np.zeros((4, 4))), reach)
    assert np.array_equal(zero.data, x)
    mix, still = Tensor(numbers(3, 4 * 4)), Tensor(numbers(4, 4))
    before = F.dyn_conv(Tensor(x), Tensor(z), mix, still, reach).data
    later = x.copy()
    later[:, 4] += 1.0
    after = F.dyn_conv(Tensor(later), Tensor(z), mix, still, reach).data
    assert np.array_equal(before[:, :4], after[:, :4])
    assert not np.allclose(before[:, 4:], after[:, 4:])


def test_dynamic_convolution_one_token_at_a_time_matches_the_whole_text():
    """Writing feeds one token at a time, with the inputs of the last 3 tokens kept: the same output as running
    the whole text at once."""
    x, z = numbers(2, 7, 4), numbers(2, 7, 3)
    mix, still = Tensor(numbers(3, 4 * 4)), Tensor(numbers(4, 4))
    reach = np.broadcast_to(np.arange(7), (2, 7))
    whole = F.dyn_conv(Tensor(x), Tensor(z), mix, still, reach).data
    steps = []
    for t in range(7):
        earlier = x[:, max(0, t - 3):t]
        steps.append(F.dyn_conv(Tensor(x[:, t:t + 1]), Tensor(z[:, t:t + 1]), mix, still, reach[:, t:t + 1],
                                earlier).data)
    assert np.allclose(np.concatenate(steps, axis=1), whole, rtol=1e-12, atol=1e-12)


def test_dynamic_convolution_never_reaches_padding():
    """Left padding, as when writing answers: a padded row gives its real tokens the same output as the same text
    alone, because no token reaches back further than its position."""
    x, z = numbers(1, 4, 3), numbers(1, 4, 2)
    mix, still = Tensor(numbers(2, 4 * 3)), Tensor(numbers(4, 3))
    alone = F.dyn_conv(Tensor(x), Tensor(z), mix, still, np.array([[0, 1, 2, 3]])).data
    padded_x = np.concatenate((numbers(1, 2, 3) * 100, x), axis=1)  # two padding tokens with large numbers
    padded_z = np.concatenate((numbers(1, 2, 2), z), axis=1)
    padded = F.dyn_conv(Tensor(padded_x), Tensor(padded_z), mix, still, np.array([[0, 0, 0, 1, 2, 3]])).data
    assert np.allclose(padded[:, 2:], alone, rtol=1e-12, atol=1e-12)


def test_dynamic_convolution_matches_the_papers_pytorch_reference():
    """Recorded with the authors' own reference function in PyTorch, 64-bit (recorders/record_dyn_conv.py): the
    output and the gradient of every input."""
    record = json.loads((REFERENCE.parent / "dyn_conv.json").read_text(encoding="utf-8"))
    given = {name: np.array(value) for name, value in record["inputs"].items()}
    tensors = {name: Tensor(given[name], requires_grad=True) for name in ("x", "z", "mix", "still")}
    reach = np.broadcast_to(np.arange(given["x"].shape[1]), given["x"].shape[:2])
    out = F.dyn_conv(tensors["x"], tensors["z"], tensors["mix"], tensors["still"], reach)
    assert np.allclose(out.data, np.array(record["output"]), rtol=1e-12, atol=1e-12)
    (out * Tensor(given["upstream"])).sum().backward()
    for name, tensor in tensors.items():
        assert np.allclose(tensor.grad, np.array(record["grads"][name]), rtol=1e-12, atol=1e-12), name
