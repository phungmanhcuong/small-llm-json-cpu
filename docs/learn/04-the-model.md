# Lesson 4: Inside the model

**You will learn:** what happens between "token numbers in" and "a score for every next token out":
embeddings, attention, the feed-forward part, and where the 134 million weights are.
**Code:** [`smalljson/model.py`](../../smalljson/model.py), about 200 lines; read it top to bottom.

## The big picture

The model reads token numbers. For each position it gives a score to every one of the 49,152 tokens: how
likely that token is to come next. To write an answer, it takes the token with the highest score, adds it
to the text, and asks again.

```mermaid
flowchart TB
    I["token numbers"] --> E["embedding table:<br>each token becomes 576 numbers"]
    E --> L1["layer 1"] --> L2["layer 2"] --> D["... 26 more layers ..."] --> L30["layer 30"]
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
    X["hidden states in"] --> N1["RMSNorm"] --> A["attention:<br>each token looks at<br>the tokens before it"]
    A --> P1(("+"))
    X --> P1
    P1 --> N2["RMSNorm"] --> F["feed-forward:<br>each token on its own"]
    F --> P2(("+"))
    P1 --> P2
    P2 --> Y["hidden states out"]
```

- **RMSNorm** rescales each token's 576 numbers to a steady size, so that no part gets huge or tiny inputs.
- **The "+" is a residual connection.** Each part adds its result to what came in, instead of replacing it.
  Information can flow straight through many layers, which makes deep models trainable.
- **Attention** is the only place where tokens share information.
- **Feed-forward** works on each token alone: it widens the 576 numbers to 1,536, mixes them, and narrows
  them back to 576.

## Attention, step by step

For every token, attention makes three lists of numbers from its hidden state:

- a **query**: what this token is looking for,
- a **key**: what this token offers,
- a **value**: what this token passes on if it is chosen.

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

## Where the 134 million weights are

| Part | Weights | Why that many |
|---|---|---|
| embedding table | 28,311,552 | 49,152 tokens × 576 numbers |
| attention, per layer | 884,736 | queries and outputs 576 × 576 each, keys and values 192 × 576 each |
| feed-forward, per layer | 2,654,208 | three tables of 576 × 1,536 |
| two norms, per layer | 1,152 | 2 × 576 |
| 30 layers | 106,202,880 | 30 × 3,540,096 |
| final norm | 576 | |
| output layer | no extra weights | it reuses the embedding table ("tied" weights) |
| **total** | **134,515,008**<!--speed_c1/dense/weights--> | |

## Writing an answer, one token at a time

```mermaid
sequenceDiagram
    participant T as text so far
    participant M as model
    T->>M: the whole prompt (first step only)
    M-->>T: best next token, added to the text
    T->>M: only the newest token
    M-->>T: best next token, added to the text
    Note over T,M: repeat until the model writes the end token, at most 72 tokens
```

- **Greedy.** The model always takes the highest score. There is no randomness, so the same model always
  gives the same answers.
- **The key/value cache.** The keys and values of earlier tokens do not change when a new token arrives.
  So the model keeps them (`KVCache`) and runs only the newest token through the layers. Without the cache,
  each new token would mean running the whole text again.

## Try it

The repo has a tiny random model with the same design: 4 layers instead of 30, 32 numbers per token instead
of 576, and 96 tokens instead of 49,152. Its tokens mean nothing, but a test checks that it gives exactly
the scores that Hugging Face's own code gives for it.

```python
>>> import torch
>>> from smalljson.checkpoint import Checkpoint, count_weights
>>> model, kind = Checkpoint("tests/fixtures/tiny_llama").load()
>>> model.config.num_hidden_layers, model.config.hidden_size
(4, 32)
>>> count_weights(model)
40224
>>> scores = model(torch.tensor([[5, 17, 42]]))
>>> scores.shape   # 1 text, 3 positions, a score for each of the 96 tokens
torch.Size([1, 3, 96])
>>> model.generate([[5, 17, 42, 9, 77, 3]], end_id=-1, pad_id=0, max_new_tokens=5)
[[10, 45, 58, 45, 43]]
```

Check the weight table above with the real model's sizes:

```python
>>> from smalljson.model import ModelConfig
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
