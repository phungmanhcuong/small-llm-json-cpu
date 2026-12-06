"""The transformer: SmolLM2's design (the "Llama" design), written out in plain PyTorch.

The big picture, from the outside in:
    LanguageModel    token numbers in; a score for every possible next token out
      Backbone       token embeddings, then the layers one after another, then a final norm
        Block        one layer: attention (each token looks at itself and the tokens before it), then a
                     feed-forward part
          Attention    with rotary positions, and a key/value cache for writing an answer token by token
          FeedForward  the "SwiGLU" design
The file defines them the other way round, small parts first, so each class only uses classes above it.
The weight names match Hugging Face's Llama model, so its weight files load directly.
"""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# What Hugging Face's LlamaConfig uses when a setting is missing from config.json.
LLAMA_DEFAULTS = {"vocab_size": 32000, "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
                  "num_attention_heads": 32, "rms_norm_eps": 1e-6, "max_position_embeddings": 2048,
                  "tie_word_embeddings": False}


@dataclass
class ModelConfig:
    """The model's sizes. The defaults are SmolLM2-135M's. (Reading a config.json is different: like Hugging Face,
    from_file fills any setting the file leaves out with Llama's own default.)"""

    vocab_size: int = 49152  # how many different tokens exist
    hidden_size: int = 576  # numbers per token between the layers
    intermediate_size: int = 1536  # width inside the feed-forward part
    num_hidden_layers: int = 30
    num_attention_heads: int = 9  # query heads
    num_key_value_heads: int = 3  # key/value heads; each one is shared by 3 query heads ("grouped-query attention")
    head_dim: int = 64  # numbers per head
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0  # sets how fast the rotary angles turn
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = True  # the output layer reuses the input embeddings

    @classmethod
    def from_file(cls, path):
        """Settings missing from the file get the defaults of Hugging Face's Llama, not SmolLM2's."""
        values = json.loads(Path(path).read_text())
        for key, value in LLAMA_DEFAULTS.items():
            if values.get(key) is None:
                values[key] = value
        rope = values.get("rope_parameters") or {}
        scaling = values.get("rope_scaling") or {}
        unsupported = (values.get("model_type") not in (None, "llama")  # Qwen2, for one, has biases it never names
                       or (scaling.get("rope_type") or scaling.get("type") or "default") != "default"
                       or (rope.get("rope_type") or "default") != "default"
                       or (values.get("hidden_act") or "silu") != "silu"
                       or values.get("attention_bias") or values.get("mlp_bias"))
        if unsupported:
            raise ValueError(f"{path}: this model uses settings that smalljson's Llama does not support")
        if values.get("rope_theta") is None:  # newer files keep it under rope_parameters; Llama's default is 10,000
            values["rope_theta"] = rope.get("rope_theta") or 10000.0
        if values.get("head_dim") is None:
            values["head_dim"] = values["hidden_size"] // values["num_attention_heads"]
        if values.get("num_key_value_heads") is None:  # older Llama files: one key/value head per query head
            values["num_key_value_heads"] = values["num_attention_heads"]
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})

    def save(self, path):
        """Hugging Face's format, so a saved dense model also loads in the transformers library."""
        data = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_act": "silu", **asdict(self)}
        Path(path).write_text(json.dumps(data, indent=1) + "\n")


class RMSNorm(nn.Module):
    """Rescales each token's numbers so that their root mean square is 1, then multiplies them by learned weights."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary positions (RoPE). Each query and key is cut into pairs of numbers, and each pair is turned by an
    angle that grows with the token's position. Then the score between two tokens depends on how far apart they
    are. Pair i turns at its own speed: theta ** (-2i / head_dim) radians per position.

    Which numbers form a pair? The RoPE paper pairs neighbours (0 with 1, 2 with 3, ...). Llama, and so SmolLM2,
    pairs number i with number i + head_dim/2. Both work; the trained weights expect Llama's way."""

    def __init__(self, head_dim, theta):
        super().__init__()
        self.head_dim, self.theta = head_dim, theta

    def speeds(self, device=None):
        """The turning speed of each pair, always in 32-bit numbers. (Kept as a stored tensor, it would be rounded
        to 16 bits when the model is, and the angles would drift far off at later positions.)"""
        steps = torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=device).float()
        return 1.0 / (self.theta ** (steps / self.head_dim))

    def forward(self, positions):
        """positions: (batch, length) -> cos and sin of every angle: (batch, length, head_dim)."""
        angles = positions[..., None].float() * self.speeds(positions.device)
        angles = torch.cat((angles, angles), dim=-1)  # the two numbers of a pair sit half a head apart
        return angles.cos(), angles.sin()

    @staticmethod
    def rotate(x, cos, sin):
        """Turn every pair (a, b) by its angle: (a cos - b sin, b cos + a sin).

        With 4 numbers x = [a0, a1, b0, b1], the pairs are (a0, b0) and (a1, b1), and swapped = [-b0, -b1, a0, a1].
        So x * cos + swapped * sin = [a0 cos - b0 sin, a1 cos - b1 sin, b0 cos + a0 sin, b1 cos + a1 sin]."""
        half = x.shape[-1] // 2
        swapped = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + swapped * sin


class KVCache:
    """The keys and values of every token so far. With it, each new token of an answer needs one short step
    through the model, not a run over the whole text again. Each layer keeps its own entry, numbered by its
    "slot"; slot i is layer i. (Why slots and not just layer numbers? A model that runs a layer twice needs two
    entries for that layer.)"""

    def __init__(self):
        self.keys, self.values = {}, {}

    def length(self):
        """How many tokens are stored already."""
        return self.keys[0].shape[2] if 0 in self.keys else 0

    def add(self, slot, keys, values):
        if slot in self.keys:
            keys = torch.cat((self.keys[slot], keys), dim=2)
            values = torch.cat((self.values[slot], values), dim=2)
        self.keys[slot], self.values[slot] = keys, values
        return keys, values


class Attention(nn.Module):
    """Each token makes a query, a key and a value. A token's output is a mix of the values of the tokens before
    it, weighted by how well its query matches their keys.

    The shape notes use SmolLM2-135M's sizes: 576 numbers per token, 9 query heads and 3 key/value heads of 64
    numbers each. `length` is the number of tokens in each row."""

    def __init__(self, config):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = (config.num_attention_heads, config.num_key_value_heads,
                                                    config.head_dim)
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x, cos, sin, mask=None, cache=None, slot=0):
        batch, length, _ = x.shape  # x: (batch, length, 576)
        q = self.q_proj(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)  # (batch, 9, length, 64)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)  # (batch, 3, length, 64)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)  # (batch, 3, length, 64)
        cos, sin = cos[:, None].to(q.dtype), sin[:, None].to(q.dtype)  # the same angles for every head
        q, k = RotaryEmbedding.rotate(q, cos, sin), RotaryEmbedding.rotate(k, cos, sin)
        if cache is not None:  # the cache keeps the 3 key/value heads before they are copied below: 3 times less memory
            k, v = cache.add(slot, k, v)
        # Which tokens each token may look at, in the three ways the model runs:
        #   a mask is given (writing answers: it also hides the left padding)  -> that mask
        #   no mask, several tokens, nothing cached before them (training)     -> is_causal: itself and earlier
        #   no mask, several new tokens after cached ones                      -> mask_after_cache
        # One new token needs no mask: it may look at everything cached, and at itself.
        if mask is None and length > 1 and k.shape[2] > length:
            mask = self.mask_after_cache(length, k.shape[2], q.device)
        share = self.heads // self.kv_heads  # each key/value head serves this many query heads
        k, v = k.repeat_interleave(share, dim=1), v.repeat_interleave(share, dim=1)
        # Without a mask, a token sees itself and the tokens before it ("causal"). In training the padding comes
        # after the text, so no real token ever looks at it (the padding positions are still computed, and the
        # loss ignores them). Generation passes a mask that also hides its padding. PyTorch takes either a mask
        # or is_causal=True, never both, so is_causal is only switched on when there is no mask.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1)
        # out: (batch, 9, length, 64) -> back to (batch, length, 576)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim))

    @staticmethod
    def mask_after_cache(new, total, device):
        """The mask for several new tokens that come after `total - new` cached ones: each new token may look at
        every cached token, and at the new tokens up to itself. Shape (new, total); True means "may look"."""
        return torch.ones(new, total, dtype=torch.bool, device=device).tril(total - new)


class FeedForward(nn.Module):
    """Works on each token alone: widen (two ways), let one way gate the other, narrow again ("SwiGLU")."""

    def __init__(self, hidden_size, inner_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inner_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inner_size, bias=False)
        self.down_proj = nn.Linear(inner_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One layer. Each part adds its result to the running numbers (a "residual" connection)."""

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = FeedForward(config.hidden_size, config.intermediate_size)

    def forward(self, x, cos, sin, mask=None, cache=None, slot=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache, slot)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    """Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model".

    It is made from its four parts. Backbone.build(config) makes new ones with random weights; the looped kind
    (kinds.py) makes a backbone from the parts of a trained one instead."""

    def __init__(self, embed_tokens, layers, norm, rotary):
        super().__init__()
        self.embed_tokens, self.layers, self.norm, self.rotary = embed_tokens, layers, norm, rotary

    @classmethod
    def build(cls, config):
        """A new backbone of the config's sizes, with random weights (loading a model fills them in later)."""
        return cls(nn.Embedding(config.vocab_size, config.hidden_size),
                   nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers)),
                   RMSNorm(config.hidden_size, config.rms_norm_eps),
                   RotaryEmbedding(config.head_dim, config.rope_theta))

    def forward(self, ids, positions, mask=None, cache=None):
        x = self.embed_tokens(ids)
        cos, sin = self.rotary(positions)
        x = self.run_layers(x, cos, sin, mask, cache)
        return self.norm(x)

    def run_layers(self, x, cos, sin, mask=None, cache=None):
        """Every layer once, in order. Layer i keeps its keys and values in cache slot i. (The looped kind's
        LoopedBackbone, in kinds.py, adds its extra passes after these.)"""
        for slot, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, cache, slot)
        return x


class LeftPaddedBatch:
    """Prompts of different lengths, padded on the left so that every row ends at the same place, where the next
    token goes. `real` marks the real tokens; `positions` count only real tokens, so padding does not move them
    (the rotary angles then match those of the prompt alone). Two prompts, [7, 8, 9] and [5, 6], with pad 0:

        ids        [[7, 8, 9], [0, 5, 6]]
        real       [[T, T, T], [F, T, T]]
        positions  [[0, 1, 2], [0, 0, 1]]   (the padding gets 0 too; the mask stops anyone looking at it)"""

    def __init__(self, prompts, pad_id, device=None):
        if not prompts or not all(prompts):
            raise ValueError("give at least one prompt, and at least one token in every prompt")
        width = max(map(len, prompts))
        self.ids = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
        self.real = torch.zeros(len(prompts), width, dtype=torch.bool, device=device)
        for row, prompt in enumerate(prompts):
            self.ids[row, width - len(prompt):] = torch.tensor(prompt, dtype=torch.long, device=device)
            self.real[row, width - len(prompt):] = True
        self.positions = (self.real.long().cumsum(-1) - 1).clamp(min=0)

    def first_mask(self):
        """What each token may look at in the first step: True means "may look". Shape (rows, 1, width, width):
        for each row, one line per token; the 1 is there so the same mask works for every attention head. A token
        sees the real tokens up to itself. A padding token sees only itself, because a line with nothing to look
        at would give NaN ("not a number") in the softmax. For one row "pad, A, B":

                   pad    A      B          <- may look at
            pad    True   False  False
            A      False  True   False
            B      False  True   True"""
        width, device = self.ids.shape[1], self.ids.device
        causal = torch.ones(width, width, dtype=torch.bool, device=device).tril()  # (width, width): the past and itself
        to_real = causal & self.real[:, None, :]  # (rows, width, width): ... but only the real tokens of each row
        itself = torch.eye(width, dtype=torch.bool, device=device)  # (width, width): every token may see itself
        return (to_real | itself)[:, None]  # (rows, 1, width, width): the 1 is for the heads, which share the mask

    def next_step(self):
        """After one new token per row: it is real, and its position is one past the row's last position.
        Returns that position and the mask for the step: shape (rows, 1, 1, tokens so far), True = may look.
        One line per row: the newest token may look at every real token so far, and at itself."""
        rows, device = self.real.shape[0], self.real.device
        self.real = torch.cat((self.real, torch.ones(rows, 1, dtype=torch.bool, device=device)), dim=1)
        self.positions = self.positions[:, -1:] + 1
        return self.positions, self.real[:, None, None, :]


class LanguageModel(nn.Module):
    """The whole model, with three ways in:

        forward(ids)        scores ("logits") for the next token at every position of whole texts
        hidden_states(ids)  the last layer's numbers for every token; training uses it and scores only the answer
        generate(prompts)   writes answers token by token with a key/value cache; it calls hidden_states too"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Backbone.build(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def hidden_states(self, ids, positions=None, mask=None, cache=None):
        """The last layer's numbers for every token. Training uses this, then scores only the answer tokens."""
        if positions is None:  # after the tokens already in the cache, if any
            start = cache.length() if cache is not None else 0
            positions = torch.arange(start, start + ids.shape[1], device=ids.device).expand(ids.shape[0], -1)
        return self.model(ids, positions, mask, cache)

    def forward(self, ids):
        return self.lm_head(self.hidden_states(ids))

    @torch.no_grad()
    def generate(self, prompts, *, end_id, pad_id, max_new_tokens=72):
        """Greedy writing: at each step take the token with the highest score. Works on a batch of prompts
        (lists of token numbers) at once. Returns the new tokens of each prompt, up to and including end_id."""
        device = self.lm_head.weight.device
        batch = LeftPaddedBatch(prompts, pad_id, device)
        cache, written = KVCache(), [[] for _ in prompts]
        done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        last = self.hidden_states(batch.ids, batch.positions, batch.first_mask(), cache)[:, -1]
        for step in range(max_new_tokens):  # rows that are done keep stepping (the batch stays one block); their
            next_ids = self.lm_head(last).argmax(-1)  # extra tokens are never kept, and rows never see each other
            for row in (~done).nonzero().flatten().tolist():
                written[row].append(next_ids[row].item())
            done |= next_ids == end_id
            if done.all() or step == max_new_tokens - 1:
                break
            positions, mask = batch.next_step()
            last = self.hidden_states(next_ids[:, None], positions, mask, cache)[:, -1]
        return written
