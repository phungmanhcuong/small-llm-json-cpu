# Lesson 7: Three kinds of model

**You will learn:** three ways to build a model from the same layers (dense, looped, mixture of experts), and
why changing a trained model's shape must keep its answers at the start.
**Code:** [`smalljson/parts/kinds/`](../../smalljson/parts/kinds/): one folder per kind (`dense/`, `looped/`,
`moe/`), and `common/` for the parts they share. `train.py --arch` picks the kind.

All three start from the same pretrained model, SmolLM2-135M-Instruct, with its 30 layers
([lesson 4](04-the-model.md)).

## Dense (`--arch dense`)

The model as it comes: 30 different layers, each used once. It has 134,515,008<!--speed_c1/dense/weights-->
weights ([`runs/speed_tests_c1.txt`](../../runs/speed_tests_c1.txt)).

```mermaid
flowchart LR
    I["tokens"] --> L1["layer 1"] --> L2["layer 2"] --> D["..."] --> L30["layer 30"] --> O["scores"]
```

## Looped (`--arch loop`)

The same layers are used more than once, so the model computes "deeper" without new weights. This is the
idea behind Universal Transformers [1].

```mermaid
flowchart LR
    I["tokens"] --> A["layers 1 to 30<br>(as in dense)"] --> B["layers 16 to 30 again:<br>the same weights,<br>each pass with a gate"] --> O["scores"]
```

Each extra pass works like this:

```text
change = (what the layer makes of old) − old
new    = old + gate × change
```

Why subtract `old`? A layer already gives back `old` plus its own edit (the "+" of lesson 4). Subtracting
`old` leaves just the edit. So a gate of 0 gives `old`, and a gate of 1 gives the layer's full output.

When the gate is 0, the change drops out and `new` is exactly `old`. The gate can still learn: nudging it a
little away from 0 moves `new` by that nudge times `change`. For example, with `old` = 10 and `change` = 4,
moving the gate from 0 to 0.01 moves `new` from 10 to 10.04. So the loss does depend on the gate, its
gradient is not 0, and training can move it. The gate's value is 0, but its slope is not: `new` = 10 + 4 × gate
is 10 when the gate is 0, and grows by 4 for every 1 the gate grows.

- **Each gate is one learned number, and it starts at 0.** At the start the extra passes change nothing,
  so the looped model gives exactly the dense model's answers. Training then decides how much each extra
  pass counts. Starting from the old answers follows the idea of growing a model without changing what it
  does [2, 3].
- **Size and speed:** 134,515,023<!--loop_v2/weights--> weights, the dense model's plus 15 gates. But it
  runs 45 layer passes instead of 30, so each training step takes longer.
- **The cache.** When the model writes an answer token by token, each pass keeps its own keys and values
  (its own numbered entry in the cache). A test checks that writing step by step gives the same scores as
  computing everything at once.

```mermaid
flowchart LR
    subgraph first ["first run of every layer"]
        S0["entry 0: layer 1"] --> S1["..."] --> S29["entry 29: layer 30"]
    end
    subgraph again ["extra passes"]
        S30["entry 30: layer 16 again"] --> S31["..."] --> S44["entry 44: layer 30 again"]
    end
    S29 --> S30
```

Why its own entry? If the second run of layer 16 used layer 16's entry, it would overwrite the keys and values
of the first run, and every later token would read the wrong ones.

### The first looped design, which failed

The first design kept every second layer (15 of 30) and ran that stack twice: the same depth, with only
81,413,568<!--speed_c1/loop/weights--> weights. But it scrambles what the model knew, because each layer
now follows a layer it was never trained to follow.

- Its loss started at 20.3999<!--loop_v1/loss@1-->, against 1.9316<!--dense_c1/loss@1--> for dense, and was
  still 0.3457<!--loop_v1/loss@117--> after 117 steps, when dense was at 0.0031<!--dense_c1/loss@117-->
  ([`runs/loop_v1/run.json`](../../runs/loop_v1/run.json), [`runs/dense_c1/run.json`](../../runs/dense_c1/run.json)).
- It learned to write JSON in the right shape, but not to read the message, and it scored 0% on all three
  tests.

Bae et al. [4] study how to turn pretrained models into layer-sharing ones without losing much quality. A
quick version with 7 minutes of training lost almost everything, which is why the gated design replaced it.

## Mixture of experts (`--arch moe`)

In every second layer (15 of 30), the feed-forward part becomes 4 copies, called **experts**. A small
**router** picks 2 of them for each token, and mixes their outputs with two weights that add up to 1.

```mermaid
flowchart LR
    T["one token's<br>hidden state"] --> R{"router:<br>a score for<br>each expert"}
    R -->|"best two"| E1["expert 1"]
    R -.->|"not picked"| E2["expert 2"]
    R -->|"best two"| E3["expert 3"]
    R -.->|"not picked"| E4["expert 4"]
    E1 --> M(("weighted<br>sum"))
    E3 --> M
    M --> O["output"]
```

- **It starts with the dense model's answers.** The 4 copies start equal, so whichever 2 the router
  picks, the output is the dense model's. This is "sparse upcycling" [5].
- **The router starts random,** so different tokens go to different experts, and the copies drift apart
  as they train.
- **A load-balancing loss** keeps the experts evenly used [6]. Without it, the router could send most tokens
  to the same two experts and leave the others untrained. So training lowers the sum of two losses: the
  answer loss, plus 0.01 times a balance penalty that grows when the experts get unequal shares of the tokens
  (worked out with small numbers below). Each of the 15 expert layers works out its own penalty, and their
  average is the one that counts. When one expert gets too many tokens, the penalty's gradient pushes the
  router's scores toward the others.
- **At the start the router's choice cannot change the answers.** The experts are still identical copies,
  so whichever two it picks, the output is the same. So at first only the small balance penalty moves the
  router. The copies drift apart because each one learns only from the tokens sent to it: after the first
  step they are no longer the same, and from then on the router's choices matter for the answers.
- **Padding is skipped in training.** In a training batch, shorter messages are filled with padding at the
  end. That padding goes to no expert, and does not count in the balance loss. (When answers are written, the
  padding does go through the experts, but nothing reads what comes out.)
- **Size and speed:** 253,988,928<!--speed_c1/moe/weights--> weights, and every token runs 2 experts in 15
  layers, so each step takes longer.

### Routing one token, with small numbers

The router gives each of the 4 experts a score. Softmax turns the scores into shares that add up to 1, the
two biggest shares are kept, and they are scaled to add up to 1 again:

```python
>>> import numpy as np
>>> from smalljson.math import Tensor
>>> from smalljson.parts.layers import functions as F
>>> scores = Tensor([2.0, 1.0, 0.5, 3.0])   # the router's scores for experts 0, 1, 2 and 3
>>> shares = F.softmax(scores)
>>> shares
Tensor([0.2321 0.0854 0.0518 0.6308])
>>> top, chosen = F.topk(shares, 2)
>>> chosen   # the two experts this token goes to
array([3, 0])
>>> top / top.sum()   # their weights, adding up to 1
Tensor([0.7311 0.2689])
```

The output is 0.73 × (expert 3's output) + 0.27 × (expert 0's output). While the experts are identical copies,
that is exactly the dense model's output, because 0.73 + 0.27 = 1.

### The balance penalty, with small numbers

For each expert, take two numbers from one batch. `choices`: the part of all the picks that went to it (each
token makes 2 picks). `router`: its probability from the router, on average over the tokens. Multiply them,
add this up over the 4 experts, and multiply by 4, so that a perfectly even split comes out as 1 (4 × 4 ×
0.25 × 0.25 = 1). That is the penalty `ExpertFeedForward.route` computes:

```python
>>> def balance(choices, router):   # each argument: one share per expert, adding up to 1
...     return 4 * (choices * router).sum()
>>> even = np.array([0.25, 0.25, 0.25, 0.25])
>>> float(balance(even, even))   # every expert gets a quarter: the value of a perfectly even split
1.0
>>> two_busy = np.array([0.5, 0.5, 0.0, 0.0])   # experts 0 and 1 get every token
>>> float(balance(two_busy, two_busy))   # with 2 choices per token, this is the largest it can be
2.0
```

(When the counted choices and the router's shares disagree, the penalty can come out a little under 1.0. It
is meant to grow when a few experts get most of the tokens, and it does.)

Which 2 experts a token picks is a yes-or-no choice, like a staircase: a tiny change to the router's scores
almost never changes it, and then it jumps. So the counted choices have no gradient (their slope is 0), and
training cannot learn from them directly; in the penalty they are fixed numbers for the step. The router's
probabilities change smoothly, so they do have a gradient. Each expert's router probability is multiplied by
that expert's part of the choices, so the busiest experts count most, and lowering their probabilities lowers
the penalty. That sends later tokens to the others.

## The three kinds side by side

| | Dense | Looped | Mixture of experts |
|---|---|---|---|
| Weights in all | 134,515,008<!--speed_c1/dense/weights--> | 134,515,023<!--loop_v2/weights--> | 253,988,928<!--speed_c1/moe/weights--> |
| Weights each token uses | all of them | all of them | about 174 million: the dense model's, plus a second expert and a router in 15 layers |
| Layer passes per token | 30 | 45 | 30 |
| Entries in the key/value cache | 30 | 45 | 30 |
| Extra loss in training | none | none | 0.01 × the average balance penalty of the 15 expert layers |

The mixture of experts holds the most weights but uses only part of them for each token. The looped model
holds almost no new weights but does the most work for each token.

## Speed on the training server

Seconds per training step of 8 messages: the 6-step speed test before comparison 1
([`runs/speed_tests_c1.txt`](../../runs/speed_tests_c1.txt)), and the real average of each run (from its
`run.json`). Comparisons 1 and 2 ran on version 0.1 of the code, which used PyTorch; comparison 3 ran on
version 0.2, which uses NumPy only:

| Kind | Weights | Speed test | Comparison 1 | Comparison 2 | Comparison 3 (NumPy) |
|---|---|---|---|---|---|
| dense | 134,515,008<!--speed_c1/dense/weights--> | 3.39<!--speed_c1/dense/speed--> s | 3.94<!--dense_c1/sec_per_step--> s | 3.66<!--dense_c2/sec_per_step--> s | 5.46<!--dense_c3/sec_per_step--> s |
| first looped design | 81,413,568<!--speed_c1/loop/weights--> | 4.33<!--speed_c1/loop/speed--> s | 3.70<!--loop_v1/sec_per_step--> s | - | - |
| gated looped design | 134,515,023<!--loop_v2/weights--> | - | - | 5.69<!--loop_v2/sec_per_step--> s | 7.54<!--loop_c3/sec_per_step--> s |
| mixture of experts | 253,988,928<!--speed_c1/moe/weights--> | 6.92<!--speed_c1/moe/speed--> s | 7.74<!--moe_c1/sec_per_step--> s | 5.26<!--moe_c2/sec_per_step--> s | 6.96<!--moe_c3/sec_per_step--> s |

- **A 6-step speed test is only a rough guide.** It read low for dense and the mixture of experts, and high
  for the first looped design. So comparison 2 gives every kind the same minutes with `--schedule time`,
  instead of planning steps from a speed test.
- **Comparison 2 runs faster** because of two review fixes: no generation cache during training (all
  kinds), and padding that skips the experts (mixture of experts only).
- **The gated looped model is slower per step than dense,** because it runs 45 layer passes instead of 30.
- **Comparison 3 is 1.3 to 1.5 times slower than comparison 2.** PyTorch runs compiled code; NumPy runs each
  step as many separate operations. Spreading NumPy's number-by-number math (SiLU, softmax, the norms) over all
  8 cores made a step slower on this server, not faster, so it was left out. [Lesson 8](08-experiments.md) shows
  that the slower training did not, by itself, cost the scores.

## Try it

Turn the tiny model from [lesson 4](04-the-model.md) into each kind and count the weights. The text counts
layers from 1; Python counts from 0, so index 2 is the third layer:

```python
>>> from smalljson.support.checkpoint import Checkpoint
>>> from smalljson.parts.kinds import Looped, MixtureOfExperts
>>> dense, _ = Checkpoint("tests/fixtures/tiny_llama").load()
>>> dense.count_weights()
40224
>>> looped, _ = Checkpoint("tests/fixtures/tiny_llama").load()
>>> Looped().apply(looped)   # 4 layers (index 0 to 3), then the top 2 (index 2 and 3) again
>>> [(extra.layer_index, extra.cache_entry) for extra in looped.model.extra_passes]   # (layer index, cache entry)
[(2, 4), (3, 5)]
>>> looped.count_weights()   # one gate number per extra pass
40226
>>> moe, _ = Checkpoint("tests/fixtures/tiny_llama").load()
>>> MixtureOfExperts().apply(moe)   # layers 2 and 4 (index 1 and 3) get 4 experts each
>>> moe.count_weights()
77344
```

## Check yourself

1. Why must the gates of the looped model start at 0?
   <details><summary>Answer</summary>

   With gates at 0, the extra passes change nothing, so the new model starts with exactly the trained
   model's answers. Training can then add the extra passes slowly. The first design did not keep the
   answers, and it lost almost everything the model knew.
   </details>
2. The mixture of experts has almost twice the weights of the dense model. Does each token use all of them?
   <details><summary>Answer</summary>

   No. In each of the 15 expert layers, a token runs only 2 of the 4 experts. That is the point of a mixture
   of experts: many weights, but only some of them work on each token.
   </details>

## References

All checked on arXiv on 6 December 2026.

1. M. Dehghani et al. *Universal Transformers.* 2018. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
2. T. Chen, I. Goodfellow, J. Shlens. *Net2Net: Accelerating Learning via Knowledge Transfer.* 2015.
   [arXiv:1511.05641](https://arxiv.org/abs/1511.05641)
3. C. Wu et al. *LLaMA Pro: Progressive LLaMA with Block Expansion.* 2024.
   [arXiv:2401.02415](https://arxiv.org/abs/2401.02415)
4. S. Bae et al. *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA.* 2024.
   [arXiv:2410.20672](https://arxiv.org/abs/2410.20672)
5. A. Komatsuzaki et al. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints.* 2022.
   [arXiv:2212.05055](https://arxiv.org/abs/2212.05055)
6. W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple
   and Efficient Sparsity.* 2021. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)

Next: [Lesson 8, experiments and lessons](08-experiments.md)
