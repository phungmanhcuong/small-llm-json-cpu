"""How a language model computes, on one page. Read this first; core/training.py shows how it learns.

    token numbers                        one whole number per token (parts/tokenizer)
      -> embedding                       each token's row of 576 numbers        parts/layers (Embedding)
      -> the layers, one after another   30 in SmolLM2-135M; each is a block:   block() below
            x = x + attention(norm(x))       a token takes in what the tokens     parts/model/attention.py
                                             before it hold (rotary positions
                                             say where each token stands)
            x = x + feed-forward(norm(x))    then each token is worked on alone   parts/model/feed_forward.py
      -> a final norm                    the "hidden states": 576 numbers per token
      -> the output layer                a score for each of the 49,152 tokens that could come next   scores()
    writing                              take the best-scoring token, add it, run again                write()

The weights live in parts/model (LanguageModel, Backbone, Block); this page is what the model does with them.
The three kinds change little here: looped runs its top layers a second time (more steps, each with a gate), and
MoE puts its experts in the place of some feed-forward parts (parts/kinds).
The sizes (30 layers, 576 numbers, 49,152 tokens) are SmolLM2-135M's; the code reads them from the model.
"""
import numpy as np

from smalljson.math import no_grad
from smalljson.parts.model import KVCache, LeftPaddedBatch


def hidden_states(model, ids, positions=None, mask=None, cache=None):
    """The model's numbers for every token: ids (rows, length) -> (rows, length, 576).

    Without positions, the tokens of each row stand at 0, 1, 2, ... (after the tokens already in the cache).
    Without a mask, each token looks at itself and the tokens before it, never ahead: that is what lets the
    model learn to guess the next token. Writing gives its own positions and mask (left-padded prompts)."""
    ids = np.asarray(ids)
    if positions is None:
        start = cache.length() if cache is not None else 0
        positions = np.broadcast_to(np.arange(start, start + ids.shape[1]), ids.shape)
    body = model.model
    x = body.embed_tokens(ids)  # each token: its row of 576 numbers
    cos, sin = body.rotary(positions)  # where each token stands, as angles for attention
    for step in body.steps():  # every layer once (looped: then the top layers again, gated)
        entry = None if cache is None else cache.entry(step.cache_entry)
        x = step.gated(x, block(body.layers[step.layer], x, cos, sin, mask, entry))
    return body.norm(x)


def block(layer, x, cos, sin, mask=None, cache=None):
    """One layer. Each half adds its result to the running numbers (a "residual" connection): first attention,
    which mixes in what the earlier tokens hold; then the feed-forward part, which works on each token alone."""
    x = x + layer.self_attn(layer.input_layernorm(x), cos, sin, mask, cache)
    return x + layer.mlp(layer.post_attention_layernorm(x))


def scores(model, hidden):
    """A score ("logit") for each of the 49,152 tokens that could come next. hidden: (..., 576), for all places or
    only some: training gives only the places it checks, writing only the last place. With tied weights the output
    layer is the embedding table: a token's score is how well the numbers match that token's row."""
    return model.lm_head(hidden)


def write(model, prompts, *, end_id, pad_id, max_new_tokens=72):
    """Greedy writing: at each step take the token with the highest score, add it, and run again. Works on a batch
    of prompts (lists of token numbers) at once. Returns the new tokens of each prompt, up to and including end_id,
    and nothing after it.

    The model reads the prompts once and keeps what attention worked out for them in a cache; after that it reads
    only each new token."""
    with no_grad():  # writing needs no gradients
        batch = LeftPaddedBatch(prompts, pad_id)  # padded on the left: every row's newest token is in the last column
        cache, written = KVCache(), [[] for _ in prompts]
        done = np.zeros(len(prompts), dtype=bool)
        # First the whole prompt, once; the cache keeps what attention worked out for it.
        last = hidden_states(model, batch.ids, batch.positions, batch.first_mask(), cache)[:, -1]
        # The output layer runs only on the last position: 49,152 scores for that one, none for the prompt.
        for step in range(max_new_tokens):  # rows that are done keep stepping (the batch stays one block);
            next_ids = scores(model, last).data.argmax(-1)  # their extra tokens are never kept
            for row in np.flatnonzero(~done):
                written[row].append(int(next_ids[row]))
            done |= next_ids == end_id
            if done.all() or step == max_new_tokens - 1:
                break
            positions, mask = batch.next_step()  # then only the new token of each row
            last = hidden_states(model, next_ids[:, None], positions, mask, cache)[:, -1]
    return written
