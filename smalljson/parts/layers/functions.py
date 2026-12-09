"""The operations a language model needs, each with its forward step and its backward step.

Each function takes tensors, works out its result with NumPy, and returns a Tensor with a pass_back function:
given the gradient of the result, pass_back returns the gradients of the inputs. The formulas come from the chain
rule, and tests/test_engine.py checks every one of them against finite differences (nudge an input a tiny bit and
watch how the result changes).

    linear, embedding          the weight tables
    rms_norm, silu, softmax    the small functions between them
    rotary, attention          positions and attention
    cross_entropy              the loss
    topk, index_add, cat       picking and joining, for the mixture of experts
    dyn_conv                   a short convolution whose weights each token makes (the dynconv kind)
"""
import math

import numpy as np

from smalljson.math.tensor import as_tensor, result


def linear(x, weight):
    """y = x @ weight.T: each output is a weighted sum of the inputs. weight has one row per output (outputs,
    inputs), as in PyTorch and in the weight files. Gradients: x gets grad @ weight; weight gets grad.T @ x,
    added up over every token.

    The tokens of every row are first stacked into one table (all tokens, inputs). Then NumPy does one big matrix
    multiplication, on all cores, instead of one small one per row: when 32 answers are written at once, one new
    token each, that is one call instead of 32 (the number of products to work out stays the same)."""
    flat_x = x.data.reshape(-1, x.shape[-1])

    def pass_back(g):
        flat_g = g.reshape(-1, g.shape[-1])
        return (flat_g @ weight.data).reshape(x.shape), flat_g.T @ flat_x
    out = flat_x @ weight.data.T
    return result(out.reshape(*x.shape[:-1], weight.shape[0]), (x, weight), pass_back)


def embedding(ids, table):
    """The rows of `table` for the token numbers `ids` (a NumPy array of whole numbers). Gradient: each picked row
    gets the gradient of its place; a token that appears twice gets both."""
    ids = np.asarray(ids)

    def pass_back(g):
        grad = np.zeros_like(table.data)
        np.add.at(grad, ids.reshape(-1), g.reshape(-1, g.shape[-1]))
        return (grad,)
    return result(table.data[ids], (table,), pass_back)


def rms_norm(x, weight, eps):
    """Each token's numbers divided by their root mean square, then multiplied by learned weights:

        y = weight * x / rms,   rms = sqrt(mean(x * x) + eps)

    Gradients, with xn = x / rms (the divided numbers) and gw = grad * weight:
        x:       (gw - xn * mean(gw * xn)) / rms
        weight:  grad * xn, added up over every token"""
    inverse = 1.0 / np.sqrt((x.data * x.data).mean(-1, keepdims=True) + eps)
    normed = x.data * inverse

    def pass_back(g):
        gw = g * weight.data
        gx = inverse * (gw - normed * (gw * normed).mean(-1, keepdims=True))
        return gx, (g * normed).reshape(-1, normed.shape[-1]).sum(0)
    return result(weight.data * normed, (x, weight), pass_back)


def silu(x):
    """SiLU: x * sigmoid(x). It keeps big positive numbers about the same and pulls negative ones toward 0.
    Gradient: sigmoid(x) * (1 + x * (1 - sigmoid(x)))."""
    sig = 0.5 * (1.0 + np.tanh(0.5 * x.data))  # equals 1 / (1 + e^-x), and never overflows for a big x
    return result(x.data * sig, (x,), lambda g: (g * sig * (1.0 + x.data * (1.0 - sig)),))


def softmax(x, axis=-1):
    """Turns scores into shares that are positive and add up to 1. With p the shares, the gradient of the scores
    is p * (grad - sum(grad * p))."""
    e = np.exp(x.data - x.data.max(axis=axis, keepdims=True))  # subtracting the biggest score avoids overflow
    p = e / e.sum(axis=axis, keepdims=True)
    return result(p, (x,), lambda g: (p * (g - (g * p).sum(axis=axis, keepdims=True)),))


def rotary(x, cos, sin):
    """Turns each pair of numbers by its angle (see RotaryEmbedding). As in Llama, number i is paired with number
    i + half (not with its neighbour): x * cos + swapped(x) * sin, where
    swapped turns (first half, second half) into (-second half, first half). A turn is a linear map, so the
    gradient is the turn backwards: grad * cos + unswapped(grad * sin), with unswapped (a, b) -> (b, -a).
    For one pair (a, b) turned by the angle t:
        forward:   (a cos t - b sin t,   b cos t + a sin t)
        backward:  (ga cos t + gb sin t, gb cos t - ga sin t)   the same turn by -t, for the gradients (ga, gb)

    x: (batch, heads, length, numbers per head); cos and sin: NumPy arrays (batch, length, numbers per head)."""
    cos, sin = cos[:, None], sin[:, None]  # the same angles for every head
    half = x.shape[-1] // 2

    def swapped(v):
        return np.concatenate((-v[..., half:], v[..., :half]), axis=-1)

    def unswapped(v):
        return np.concatenate((v[..., half:], -v[..., :half]), axis=-1)
    return result(x.data * cos + swapped(x.data) * sin, (x,), lambda g: (g * cos + unswapped(g * sin),))


def attention(q, k, v, mask=None):
    """Attention, with key/value heads shared by several query heads.

    q: (batch, heads, new tokens, d); k and v: (batch, key/value heads, all tokens, d). Each key/value head serves
    `group` query heads in a row: query heads 0 to 2 use key/value head 0, and so on. So the queries are first
    put in groups, one per key/value head: (batch, key/value heads, group * new tokens, d). Each group then meets
    its keys in one matrix multiplication, and the keys and values are never copied for every query head.
    `new` is smaller than `total` when writing an answer with the key/value cache: the new token's query meets
    the keys of every token so far.
    mask: True where a token may look, the same for every head: (new tokens, all tokens) for every row alike, or
    (batch, 1, new tokens, all tokens), one per row. None means "causal": each token sees itself and every token
    before it.

        scores = q @ k.T / sqrt(d)    how well each query matches each key
        p      = softmax(scores)      masked places get 0
        out    = p @ v                a mix of the values

    The gradients go back up those three lines (g is the gradient of out):
        v:       p.T @ g
        p:       g @ v.T
        scores:  p * (grad of p - sum(grad of p * p))        (softmax)
        q:       grad of scores @ k / sqrt(d)
        k:       grad of scores.T @ q / sqrt(d)
    The query heads of a group sit in one multiplication, so their key and value gradients add up in it.

    In SmolLM2: 9 query heads and 3 key/value heads, so group = 3. Queries (batch, 9, tokens, 64) become
    (batch, 3, 3 * tokens, 64): in each group, the first head's tokens, then the second's, then the third's."""
    batch, heads, new, d = q.shape
    kv_heads, total = k.shape[1], k.shape[2]
    group = heads // kv_heads
    queries = q.data.reshape(batch, kv_heads, group * new, d)  # head h = kv head * group + j; rows go (j, token)
    # A plain Python number. A NumPy number (np.sqrt gives one) would be 64-bit, and NumPy 2 turns 32-bit numbers
    # times a 64-bit NumPy number into 64-bit numbers: the whole model would quietly run in 64 bits, slower.
    scale = 1.0 / math.sqrt(d)
    scores = (queries @ k.data.swapaxes(-1, -2)) * scale  # (batch, key/value heads, group * new, total)
    if mask is None:
        mask = np.tri(new, total, total - new, dtype=bool)  # each new token sees every earlier token, and itself
    elif np.ndim(mask) not in (2, 4):  # a (batch, new, total) mask would line up its rows with the heads instead
        raise ValueError("the mask must be (new tokens, all tokens) or (batch, 1, new tokens, all tokens)")
    if not np.asarray(mask).any(-1).all():  # softmax over nothing is 0 / 0, and that NaN would reach every gradient
        raise ValueError("every token must be allowed to look at one token at least, itself for example")
    # The rows of each group are the first head's tokens, then the second's, and so on; so the mask, one row per token,
    # is repeated once per head of the group.
    scores = np.where(np.concatenate([mask] * group, axis=-2), scores, -np.inf)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)

    def pass_back(g):  # shapes: rows = group * new, d = numbers per head
        g = g.reshape(batch, kv_heads, group * new, d)  # (batch, kv heads, rows, d)
        gp = g @ v.data.swapaxes(-1, -2)  # (batch, kv heads, rows, total)
        gscores = p * (gp - (gp * p).sum(-1, keepdims=True))  # the same shape
        gq = (gscores @ k.data) * scale  # (batch, kv heads, rows, d), then back to (batch, heads, new, d)
        gk = (gscores.swapaxes(-1, -2) @ queries) * scale  # (batch, kv heads, total, d)
        return gq.reshape(batch, heads, new, d), gk, p.swapaxes(-1, -2) @ g  # the last: v's, like k's
    return result((p @ v.data).reshape(batch, heads, new, d), (q, k, v), pass_back)


def cross_entropy(logits, targets):
    """The mean, over the rows, of minus the log of the probability given to the right token. logits: (rows,
    vocabulary); targets: (rows,) whole numbers. Gradient of the logits: (softmax of the row, minus 1 at the right
    token) / rows. Unlike PyTorch's, it skips nothing: pick the scored rows first (loss() in core/training.py does). A target
    below 0, such as NOT_SCORED (-100), is refused: NumPy would read it as a place counted from the end."""
    targets = np.asarray(targets)
    if (targets < 0).any():
        raise ValueError("a target below 0 is not a token number: leave out the rows that are not scored first")
    shifted = logits.data - logits.data.max(-1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    rows = np.arange(len(targets))

    def pass_back(g):
        grad = np.exp(log_p)
        grad[rows, targets] -= 1.0
        return (grad * (g / len(targets)),)
    return result(np.asarray(-log_p[rows, targets].mean(), dtype=logits.dtype), (logits,), pass_back)


def topk(x, k):
    """The k biggest numbers along the last axis, biggest first, and where they were (a NumPy array of whole
    numbers). Only the numbers carry a gradient; it goes back to the places they were taken from."""
    where = np.argsort(-x.data, axis=-1, kind="stable")[..., :k]

    def pass_back(g):
        full = np.zeros_like(x.data)
        np.put_along_axis(full, where, g, axis=-1)
        return (full,)
    return result(np.take_along_axis(x.data, where, axis=-1), (x,), pass_back), where


def index_add(base, rows, values):
    """A copy of `base` with `values` added to the given rows (a row that is given twice gets both). Gradients:
    base gets the gradient as it is; values get the gradient of their rows."""
    base = as_tensor(base)
    out = base.data.copy()
    np.add.at(out, rows, values.data)
    return result(out, (base, values), lambda g: (g, g[rows]))


def cat(tensors, axis=0):
    """Joins tensors along an axis. The gradient is cut back into the same pieces."""
    tensors = [as_tensor(t) for t in tensors]
    cuts = np.cumsum([t.shape[axis] for t in tensors])[:-1]
    return result(np.concatenate([t.data for t in tensors], axis=axis), tuple(tensors),
                  lambda g: tuple(np.split(g, cuts, axis=axis)))


def dyn_conv(x, z, mix, still, reach, earlier=None):
    """A dynamic short convolution ("Dynamic Short Convolutions Improve Transformers", Sieberling, Runwal, Panda,
    Kim, NeurIPS 2026). Each number of a token is mixed with the same number of the W - 1 tokens before it, with
    weights that the token makes for itself:

        y[t] = x[t] + sum over k = 0 .. W-1 of (G[t, k] + still[k]) * x[t - k]      (one weight per number)
        G[t] = z[t] @ mix, read as W rows of D weights

    x: (rows, length, D), the numbers to mix. z: (rows, length, R), a short summary of each token (a small linear
    layer makes it). mix: (R, W * D). still: (W, D), the same for every token. reach: (rows, length) whole numbers,
    how many earlier tokens each token may reach back to (its position: padding and the time before the text are
    never reached). earlier: (rows, H, D) or None, the inputs of up to W - 1 tokens before x, kept from earlier
    writing steps; they get no gradient.

    The paper's code works the same way: the filters are made again in the backward step, not kept. Gradients,
    with xs[k] = x shifted back by k (0 where it may not reach) and f[k] = G[:, :, k] + still[k]:
        x gets the gradient itself, plus each grad * f[k] moved forward by k; z gets (grad * xs[k]) @ mix[k].T,
        added up over k; mix[k] gets z.T @ (grad * xs[k]); still[k] gets grad * xs[k], added up over the tokens."""
    rows, length, width = x.shape
    taps = still.shape[0]
    kept = np.zeros((rows, 0, width), dtype=x.dtype) if earlier is None else np.asarray(earlier, dtype=x.dtype)
    # Zeros for the time before the kept tokens, then the kept tokens, then x: a token at place t of x is at
    # place lead + t, and the tap k of it reads place lead + t - k.
    lead = taps - 1 + kept.shape[1]
    padded = np.concatenate((np.zeros((rows, taps - 1, width), dtype=x.dtype), kept, x.data), axis=1)
    may = np.asarray(reach)[..., None]  # (rows, length, 1): tap k may be used where k <= reach

    def tap(k):
        """x shifted back by k places, 0 where the token may not reach that far."""
        return padded[:, lead - k:lead - k + length] * (may >= k)

    def filters():
        """Each token's own mixing weights plus the still ones: (rows, length, taps, width). Made again in the
        backward step instead of kept: they are taps times bigger than x."""
        return (z.data @ mix.data).reshape(rows, length, taps, width) + still.data

    made = filters()
    out = x.data + sum(made[:, :, k] * tap(k) for k in range(taps))
    del made

    def pass_back(g):
        made = filters()
        per_tap = [g * tap(k) for k in range(taps)]  # the gradient of each tap's weights
        d_made = np.stack(per_tap, axis=2).reshape(rows, length, taps * width)
        d_z = d_made @ mix.data.T
        d_mix = z.data.reshape(-1, z.shape[-1]).T @ d_made.reshape(-1, taps * width)
        d_still = np.stack([part.sum(axis=(0, 1)) for part in per_tap])
        d_padded = np.zeros_like(padded)
        for k in range(taps):
            d_padded[:, lead - k:lead - k + length] += g * made[:, :, k] * (may >= k)
        return g + d_padded[:, lead:], d_z, d_mix, d_still
    return result(out, (x, z, mix, still), pass_back)
