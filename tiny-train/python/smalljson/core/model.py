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

Writing an answer (take the best-scoring token, add it, run again) is in the full version: write() in
smalljson/core/model.py at the top of the repo.

The weights live in parts/model (LanguageModel, Backbone, Block); this page is what the model does with them.
The sizes in the comments (30 layers, 576 numbers, 49,152 tokens) are SmolLM2-135M's; the code reads them from the
model. The tiny model has 4 layers and 96 numbers per token, with the same 49,152 tokens.
"""
import numpy as np


def hidden_states(model, ids):
    """The model's numbers for every token: ids (rows, length) -> (rows, length, 576).

    The tokens of each row stand at 0, 1, 2, ... Each token looks at itself and the tokens before it, never ahead:
    that is what lets the model learn to guess the next token."""
    ids = np.asarray(ids)
    positions = np.broadcast_to(np.arange(0, ids.shape[1]), ids.shape)
    body = model.model
    x = body.embed_tokens(ids)  # each token: its row of 576 numbers
    cos, sin = body.rotary(positions)  # where each token stands, as angles for attention
    for layer in body.layers:  # every layer once, in order
        x = block(layer, x, cos, sin)
    return body.norm(x)


def block(layer, x, cos, sin):
    """One layer. Each half adds its result to the running numbers (a "residual" connection): first attention,
    which mixes in what the earlier tokens hold; then the feed-forward part, which works on each token alone."""
    x = x + layer.self_attn(layer.input_layernorm(x), cos, sin)
    return x + layer.mlp(layer.post_attention_layernorm(x))


def scores(model, hidden):
    """A score ("logit") for each of the 49,152 tokens that could come next. hidden: (..., 576), for all places or
    only some: training gives only the places it checks. With tied weights the output
    layer is the embedding table: a token's score is how well the numbers match that token's row."""
    return model.lm_head(hidden)
