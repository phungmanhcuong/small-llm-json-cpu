# Lesson 4: Inside the model

**You will learn:** what happens between "token numbers in" and "a score for every next token out":
embeddings, attention, the feed-forward part, and where the 135 million weights are.
**Code:** start with the model page, [`smalljson/core/model.py`](../../smalljson/core/model.py): it runs the whole
model in a few lines. The parts it uses are in [`smalljson/parts/model/`](../../smalljson/parts/model/), one file
per idea: `attention.py`, `feed_forward.py`, `rms_norm.py`, `rotary_embedding.py`, `block.py` (the weights of
one layer), `backbone.py` (the stack of layers) and `language_model.py` (the whole model's weights). The math of
each part is in
[`smalljson/parts/layers/functions.py`](../../smalljson/parts/layers/functions.py).

## The big picture

The model reads token numbers. For each position it gives a score to every one of the 49,152 tokens: how
likely that token is to come next. To write an answer, it takes the token with the highest score, adds it
to the text, and asks again.

```mermaid
flowchart TB
    I["token numbers"] --> E["embedding table:<br>each token becomes 576 numbers"]
    E --> L1["layer 1"] --> L2["layer 2"] --> D["... 27 more layers ..."] --> L30["layer 30"]
    L30 --> N["final norm"]
    N --> O["output layer:<br>a score for each of the 49,152 tokens"]
    O --> P["next token = the highest score"]
```

The 576 numbers that stand for a token are its **hidden state**. Each layer reads all the hidden states and
adds a change to each one. After 30 layers, the hidden state of the last token holds what the model
expects next.

## One layer

```mermaid
flowchart TB
    X["hidden states in"] --> N1["RMSNorm"] --> A["attention:<br>each token looks at itself<br>and the tokens before it"]
    A --> P1(("+"))
    X --> P1
    P1 --> N2["RMSNorm"] --> F["feed-forward:<br>each token on its own"]
    F --> P2(("+"))
    P1 --> P2
    P2 --> Y["hidden states out"]
```

- **RMSNorm** divides each token's 576 numbers by their root mean square (the square root of the average of
  their squares, plus a tiny number so it never divides by 0), so the numbers stay near 1 in size through all
  30 layers. Then it multiplies each of the
  576 by its own learned weight (the norm's 576 weights in the table below). Those weights do not undo the
  first step: they let training make some of the 576 count more than others.
- **The "+" is a residual connection.** Each part adds its result to what came in, instead of replacing it.
  Information can flow straight through many layers, which makes deep models trainable.
- **Attention** is the only place where tokens share information.
- **Feed-forward** works on each token alone. A weight table turns a list of numbers into a new list, where
  each new number is a weighted sum of all the old ones (more on that below). Two weight tables each widen the
  576 numbers to 1,536: one wide list holds possible features of the token, and the other decides how much of
  each to let through. One of
  the two results goes through SiLU, a smooth curve that keeps big positive numbers about the same and pulls
  negative numbers close to 0. Then the two lists are multiplied number by number, so the first works like a
  dimmer on the second: a number near 0 turns its partner almost off. A third table narrows the result back
  to 576. This is the "SwiGLU" design, and it is why the weight table below counts three tables of 576 × 1,536.

SiLU on a few numbers. A `Tensor` holds a table of numbers (a NumPy array); [lesson 5](05-training.md) shows
what else it keeps.

```python
>>> from smalljson.math import Tensor
>>> from smalljson.parts.layers import functions as F
>>> F.silu(Tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
Tensor([-0.1423 -0.2689  0.      0.7311  2.8577])
```

## Attention, step by step

For every token, attention makes three lists of numbers from its hidden state, each with its own weight table
(`q_proj`, `k_proj` and `v_proj`; what a weight table does is shown further down):

- a **query**: what this token is looking for,
- a **key**: what this token offers,
- a **value**: what this token passes on if it is chosen.

Think of a Python dictionary that allows fuzzy lookups. The query is what you search for ("where is the
number of items?"); each earlier token's key says what it is about ("I am a number"); and instead of returning
one value, the lookup returns a mix of all the values, mostly from the tokens whose keys match best.

Each token compares its query with the keys of the earlier tokens and its own. Good matches get high weights,
and the weights add up to 1 (this is what "softmax" does). The token's output is the weighted mix of the
values.

```mermaid
flowchart LR
    Q["query of ␣boxes"] --> S["compared with the keys of:<br>Please, ␣pick, ␣up, ␣, 1, 2, ␣boxes"]
    S --> W["weights that add up to 1<br>(softmax)"]
    W --> M["output: the weighted<br>mix of their values"]
```

- **It only looks back ("causal").** A token never sees the tokens after it. In training, this stops the
  model from cheating by reading the very token it must predict.
- **9 heads.** Attention runs 9 times side by side, each time with 64 numbers, so that different heads can
  look for different things.
- **Shared keys and values.** The 9 query heads share 3 key/value heads, 3 query heads each. This is called
  grouped-query attention; it saves memory and time.
- **Rotary positions (RoPE).** Attention alone does not know the order of the tokens. So before comparing,
  each query and key is turned by an angle that grows with its position. Then how well two tokens match
  depends on how far apart they are.

The "only looks back" rule as a table, for the 4 tokens of "Please pick up boxes". Each row is one token, and
"yes" marks what it may look at. The yeses form a triangle, which is why this mask is often called triangular:

| token | Please | ␣pick | ␣up | ␣boxes |
|---|---|---|---|---|
| Please | yes | no | no | no |
| ␣pick | yes | yes | no | no |
| ␣up | yes | yes | yes | no |
| ␣boxes | yes | yes | yes | yes |

### Attention with small numbers

Three tokens, each with a key and a value of just 2 numbers. Token 3 compares its query with every key (a "dot
product": multiply the numbers pair by pair and add them up). Softmax turns the scores into weights that add up
to 1, and the output is the weighted mix of the values. The example uses NumPy (`np.array` makes a table of
numbers). `@` is matrix multiplication, which does two simple things here. `keys @ query`, shapes (3, 2) @ (2,)
giving (3,), takes the dot product of each row of `keys` with the query: 3 dot products, one per token.
`weights @ values`, shapes (3,) @ (3, 2) giving (2,), adds up the rows of `values`, each multiplied by its
weight.

```python
>>> import numpy as np
>>> keys = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])     # what tokens 1, 2 and 3 offer
>>> values = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])  # what they pass on
>>> query = np.array([2.0, 0.0])                               # what token 3 looks for
>>> scores = keys @ query
>>> scores
array([2., 0., 2.])
>>> np.exp(scores)   # how softmax works: e (about 2.718) to the power of each score ...
array([7.3890561, 1.       , 7.3890561])
>>> weights = np.exp(scores) / np.exp(scores).sum()   # ... divided by their total, 15.78
>>> weights.round(2)
array([0.47, 0.06, 0.47])
>>> F.softmax(Tensor(scores))   # the model's own softmax gives the same weights
Tensor([0.4683 0.0634 0.4683])
>>> (weights @ values).round(1)
array([7., 3.])
```

Token 1 and token 3 match the query best, so they give most of the output. Token 2 still gets 0.06, not 0:
e to the power 0 is 1, so every token gets a small share. Two more details in the real model:
each score is first divided by 8 (the square root of the 64 numbers per head), which keeps the scores from
growing too big; and token 2 would compare its query only with the keys of tokens 1 and 2, never 3
("causal").

### Why turning by position works

A rotary position turns each pair of numbers by an angle: position × a fixed speed. (Each head's 64 numbers are
taken as 32 pairs; a pair is a point, like the tip of an arrow from the centre.) Turning two arrows by the same
angle does not change the angle between them, so their match does not change either. The speed is an angle per
position, in radians (a full turn is about 6.28). Match a query at position 4 with a key at position 1 (a token
looks back), and the match is the same as for positions 14 and 11. Only the distance, 3, counts:

```python
>>> import math
>>> def turn(pair, angle):   # turn a pair of numbers (a point) around the centre by an angle
...     a, b = pair
...     return (a * math.cos(angle) - b * math.sin(angle), b * math.cos(angle) + a * math.sin(angle))
>>> def match(q, k):          # the dot product of two pairs
...     return q[0] * k[0] + q[1] * k[1]
>>> query, key, speed = (1.0, 0.0), (0.6, 0.8), 0.3
>>> round(match(turn(query, 4 * speed), turn(key, 1 * speed)), 4)     # query at 4, key at 1
0.9996
>>> round(match(turn(query, 14 * speed), turn(key, 11 * speed)), 4)   # query at 14, key at 11: the same distance
0.9996
>>> round(match(turn(query, 2 * speed), turn(key, 1 * speed)), 4)     # query at 2, key at 1: another distance
0.8096
```

In the real model, each head's 64 numbers form 32 pairs. Llama pairs number i with number i + 32, not with
its neighbour (`RotaryEmbedding` in the code). Each pair turns at its own speed: the fast pairs tell nearby
tokens apart, and the slow pairs keep track of longer distances. Think of a clock: the second hand moves a lot
in one second, so it tells two nearby moments apart, but it is back in the same place every minute. The hour
hand barely moves in a second, but it tells hours apart.

## What a weight table does

Most of the model's weights sit in weight tables: `Linear` in the code
([`parts/layers/layers.py`](../../smalljson/parts/layers/layers.py)). A table with 3 inputs and 2 outputs holds 3 × 2
weights; each output is a weighted sum of all the inputs:

```python
>>> from smalljson.parts.layers import Linear
>>> table = Linear(3, 2)
>>> table.weight.data[...] = [[1.0, 0.0, 2.0], [0.5, 0.5, 0.0]]   # set the 6 weights by hand
>>> table(Tensor([[1.0, 2.0, 3.0]]))   # 1x1 + 0x2 + 2x3 = 7, and 0.5x1 + 0.5x2 + 0x3 = 1.5
Tensor([[7.  1.5]])
```

Three things in that code. `Linear(3, 2)` keeps its weights as 2 rows of 3: one row per output.
`table.weight.data` is the NumPy array that holds them, and `[...] =` writes new numbers into that array.
And the input is one row of 3 numbers (`[[...]]`): the model sends many tokens through a table at once, one
row per token.

So a table from 576 numbers to 1,536 numbers holds 576 × 1,536 weights, and the model learns all of them.

## Where the 135 million weights are

| Part | Weights | Why that many |
|---|---|---|
| embedding table | 28,311,552 | 49,152 tokens × 576 numbers |
| attention, per layer | 884,736 | queries and outputs 576 × 576 each, keys and values 192 × 576 each |
| feed-forward, per layer | 2,654,208 | three tables of 576 × 1,536 |
| two norms, per layer | 1,152 | 2 × 576 |
| 30 layers | 106,202,880 | 30 × 3,540,096 |
| final norm | 576 | |
| output layer | no extra weights | it reuses the embedding table ("tied" weights): a token's score is the dot product of the last 576 numbers with that token's row of the table |
| **total** | **134,515,008**<!--speed_c1/dense/weights--> | |

The output layer, in plain words: to score a token, take the dot product of the last hidden state (576
numbers) with that token's row of the embedding table. A row that points the same way as the hidden state
gets a high score, just as a key that matches a query does in attention. "Points the same way" means that
where one list has a big positive number, so does the other, and the same for negative numbers: then the
products are positive and add up to a big score. Opposite signs give negative products. These scores are raw
numbers, called logits: they can be negative or bigger than 1. Only softmax turns them into probabilities,
and for softmax only the gaps between the scores matter.

## The shapes of the numbers

The model keeps its numbers in NumPy arrays (inside `Tensor`s). Their shapes, for one message of 7 tokens:
the first number, 1, is the batch size, how many messages go through together. For the heads, each token's 576
numbers are cut into 9 pieces of 64, and then the order changes from (tokens, heads) to (heads, tokens). So each
head gets its own table of 7 × 64, and NumPy runs all 9 heads at once.

| Step | Shape | Meaning |
|---|---|---|
| token numbers | (1, 7) | 1 message, 7 tokens |
| after the embedding | (1, 7, 576) | 576 numbers per token |
| queries, cut into heads | (1, 9, 7, 64) | 9 heads, 7 tokens, 64 numbers each |
| keys and values, out of k_proj and v_proj | (1, 7, 192) | 3 heads × 64 numbers |
| keys and values, cut into heads | (1, 3, 7, 64) | only 3 heads: they are shared |
| after attention, the 9 heads side by side | (1, 7, 576) | what goes into o_proj |
| inside the feed-forward part | (1, 7, 1536) | the widened numbers; there are two such lists |
| after the last layer | (1, 7, 576) | back to 576 numbers per token |
| scores | (1, 7, 49152) | a score for every possible token, at every position |

The keys and values have only 3 heads. Query heads 1 to 3 use key/value head 1, heads 4 to 6 use head 2, and
heads 7 to 9 use head 3. So the engine's `attention` puts the queries in 3 groups, one per key/value head: their
shape (1, 9, 7, 64) becomes (1, 3, 21, 64), 3 heads × 7 tokens in each group. (With more than two axes, `@`
multiplies the last two, and does it once for each place on the axes before them: here once per group.) Each
group then meets its own
keys in one matrix multiplication: (1, 3, 21, 64) @ (1, 3, 64, 7), the keys turned on their side, gives
(1, 3, 21, 7). That is three 7 × 7 tables of scores per group, one for each head, and the 7 × 7 "only look
back" table is used once for each of them. No key or value is copied. The 9 outputs, of 64 numbers each, are
then put side by side (576 numbers) and go through one more table, `o_proj`:

```mermaid
flowchart LR
    X["one token's<br>576 numbers"] --> Q["q_proj:<br>9 query heads of 64"]
    X --> KV["k_proj and v_proj:<br>3 key heads and<br>3 value heads of 64"]
    KV --> A["key/value head 1"] & B["key/value head 2"] & C["key/value head 3"]
    Q --> Q1["query heads 1, 2, 3"] & Q2["query heads 4, 5, 6"] & Q3["query heads 7, 8, 9"]
    A -->|"shared by"| Q1
    B -->|"shared by"| Q2
    C -->|"shared by"| Q3
    Q1 & Q2 & Q3 --> J["9 outputs of 64,<br>side by side: 576"]
    J --> O["o_proj:<br>576 numbers out"]
```

## Writing an answer, one token at a time

```mermaid
sequenceDiagram
    participant T as text so far
    participant M as model
    participant C as cache
    T->>M: step 1: the whole prompt
    M->>C: save the keys and values of every prompt token
    M-->>T: best next token, added to the text
    T->>M: step 2: only the newest token
    C-->>M: the saved keys and values
    M->>C: add the newest token's keys and values
    M-->>T: best next token, added to the text
    Note over T,C: repeat step 2 until the end token (72 tokens at most)
```

- **Greedy.** The model always takes the highest score. There is no randomness, so the same model always
  gives the same answers.
- **The key/value cache.** The keys and values of earlier tokens do not change when a new token arrives.
  So the model saves them (`KVCache`) and runs only the newest token through the layers. The newest token's
  query is compared with all the saved keys and its own, so the model still sees the whole prompt. Without the
  cache, each new token would mean running the whole text again.

## Try it

The repo has a tiny random model with the same design: 4 layers instead of 30, 32 numbers per token instead
of 576, and 96 tokens instead of 49,152. Its tokens mean nothing, but a test checks that it gives exactly
the scores that Hugging Face's own code gives for it.

`write` takes the model and a list of prompts (here one prompt, so the list holds one list of token numbers).
`end_id=-1` means "never stop early": this random model would otherwise stop whenever it happened to write the
end token. `pad_id` is the filler for prompts of different lengths, which this single prompt does not need.

```python
>>> from smalljson.core.model import hidden_states, scores, write
>>> from smalljson.support.checkpoint import Checkpoint
>>> model, kind = Checkpoint("tests/fixtures/tiny_llama").load()
>>> model.config.num_hidden_layers, model.config.hidden_size
(4, 32)
>>> model.count_weights()
40224
>>> hidden = hidden_states(model, np.array([[5, 17, 42]]))   # 1 text, 3 positions, 32 numbers each
>>> next_scores = scores(model, hidden)
>>> next_scores.shape   # 1 text, 3 positions, a score for each of the 96 tokens
(1, 3, 96)
>>> next_token = next_scores.data[0, -1].argmax().item()   # the last position's highest score
>>> write(model, [[5, 17, 42]], end_id=-1, pad_id=0, max_new_tokens=1) == [[next_token]]
True
>>> model.model.embed_tokens(np.array([[5, 17, 42]])).shape   # 32 numbers per token in this tiny model
(1, 3, 32)
>>> write(model, [[5, 17, 42, 9, 77, 3]], end_id=-1, pad_id=0, max_new_tokens=5)
[[10, 45, 58, 45, 43]]
```

`scores.data` is the NumPy array inside the result. What do its 3 positions mean? Each token may only look
back, so position 0 has seen `[5]` and guesses the token after 5, position 1 has seen `[5, 17]` and guesses the
token after 17, and position 2 has seen `[5, 17, 42]` and guesses the next new token. Training runs every
position at once, and scores those whose next token is part of the answer ([lesson 5](05-training.md)). Writing
only needs the last one, so `write` takes the last position's
numbers (`[:, -1]`) and works out scores only for that position. The check above shows it: the first token
`write` writes is the last position's best score. (Why prompts of different lengths are padded on the left
when they are written in one batch: [lesson 6](06-testing.md).)

Check the weight table above with the real model's sizes:

```python
>>> from smalljson.parts.model import ModelConfig
>>> c = ModelConfig()   # SmolLM2-135M's sizes are the defaults
>>> attention = 2 * c.hidden_size * c.num_attention_heads * c.head_dim + 2 * c.hidden_size * c.num_key_value_heads * c.head_dim
>>> feed_forward = 3 * c.hidden_size * c.intermediate_size
>>> attention, feed_forward
(884736, 2654208)
>>> c.vocab_size * c.hidden_size + c.num_hidden_layers * (attention + feed_forward + 2 * c.hidden_size) + c.hidden_size
134515008
```

## Check yourself

1. Why does the model need positions at all, if attention already sees every earlier token?
   <details><summary>Answer</summary>

   Attention compares queries with keys, and without positions "boxes before pick" would look the same as
   "pick before boxes". Rotary positions turn the queries and keys by angles that depend on position, so
   order and distance matter.
   </details>
2. What would happen in training if attention could look at later tokens?
   <details><summary>Answer</summary>

   The model would read the very token it must predict and copy it. The loss would fall to nearly zero
   without the model learning anything useful.
   </details>

Next: [Lesson 5, training](05-training.md)
