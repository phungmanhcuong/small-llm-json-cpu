"""The whole model: token numbers in, a score for every possible next token out; and writing answers with it."""
import numpy as np

from smalljson.math import no_grad
from smalljson.parts.layers import Linear, Module
from smalljson.parts.model.backbone import Backbone, KVCache, LeftPaddedBatch


class LanguageModel(Module):
    """The whole model, with three ways in:

        forward(ids)        scores ("logits") for the next token at every position of whole texts
        hidden_states(ids)  the last layer's numbers for every token; training uses it and scores only the answer
        generate(prompts)   writes answers token by token with a key/value cache; it calls hidden_states too

    The output layer (lm_head) gives a score to each of the 49,152 tokens. With tied weights it reuses the
    embedding table: a token's score is how well the last layer's numbers match that token's row."""

    def __init__(self, config):
        self.config = config
        self.model = Backbone.build(config)  # named "model" because Hugging Face's weight names start "model."
        shared = self.model.embed_tokens.weight if config.tie_word_embeddings else None
        self.lm_head = Linear(config.hidden_size, config.vocab_size, shared_weight=shared)

    def hidden_states(self, ids, positions=None, mask=None, cache=None):
        """The last layer's numbers for every token: (batch, length, 576). ids: whole numbers (batch, length)."""
        ids = np.asarray(ids)
        if positions is None:  # after the tokens already in the cache, if any
            start = cache.length() if cache is not None else 0
            positions = np.broadcast_to(np.arange(start, start + ids.shape[1]), ids.shape)
        return self.model(ids, positions, mask, cache)

    def forward(self, ids):
        return self.lm_head(self.hidden_states(ids))

    def generate(self, prompts, *, end_id, pad_id, max_new_tokens=72):
        """Greedy writing: at each step take the token with the highest score. Works on a batch of prompts
        (lists of token numbers) at once. Returns the new tokens of each prompt, up to and including end_id, and
        nothing after it."""
        with no_grad():  # writing needs no gradients
            batch = LeftPaddedBatch(prompts, pad_id)
            cache, written = KVCache(), [[] for _ in prompts]
            done = np.zeros(len(prompts), dtype=bool)
            last = self.hidden_states(batch.ids, batch.positions, batch.first_mask(), cache)[:, -1]
            # The output layer runs only on the last position: 49,152 scores for that one, none for the prompt.
            for step in range(max_new_tokens):  # rows that are done keep stepping (the batch stays one block);
                next_ids = self.lm_head(last).data.argmax(-1)  # their extra tokens are never kept
                for row in np.flatnonzero(~done):
                    written[row].append(int(next_ids[row]))
                done |= next_ids == end_id
                if done.all() or step == max_new_tokens - 1:
                    break
                positions, mask = batch.next_step()
                last = self.hidden_states(next_ids[:, None], positions, mask, cache)[:, -1]
        return written
