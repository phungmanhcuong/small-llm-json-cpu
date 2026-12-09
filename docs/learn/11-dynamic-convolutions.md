# Lesson 11: Dynamic short convolutions

This lesson adds an idea from a 2026 research paper to the model, and tests whether it helps here. The paper is
"Dynamic Short Convolutions Improve Transformers" by Oliver Sieberling, Bharat Runwal, Rameswar Panda and Yoon Kim
(MIT and the MIT-IBM Watson AI Lab, NeurIPS 2026, [arXiv 2606.03825](https://arxiv.org/abs/2606.03825)). The
authors' own code is at [github.com/OliverSieberling/dynamic-conv1d](https://github.com/OliverSieberling/dynamic-conv1d).

## The idea in one picture

Attention lets a token look at any token before it, near or far. But much of language is local. Take "the old can
opener" against "the old can swim": the word after "can" decides how "the old can" should be read. A model can learn
such short-range patterns through attention, but the paper argues that a small tool made for them works better.

That tool is a **short convolution**: each token mixes in the token just before it, the one before that, and so on,
up to 3 tokens back (a window of 4). It mixes each of its numbers only with the same number of those tokens:

```
y[t] = x[t]  +  w[0] * x[t]  +  w[1] * x[t-1]  +  w[2] * x[t-2]  +  w[3] * x[t-3]      (each w: one weight per number)
```

In an ordinary ("static") convolution, the weights `w` are the same for every token. In a **dynamic** convolution,
each token makes its own weights from what it holds. So "can" followed by "opener" can mix differently from "can"
followed by "swim".

The weights come from two small tables, so they cost little: the token's numbers go down to 16 numbers (`conv_in`),
then up to the 4 x width weights (`conv_mix`). One more table, `conv_still`, adds weights that every token shares.

## Where it goes

The paper tries two places:

| Place | What gets a convolution | In this repo |
|---|---|---|
| **qkv** | the query, key and value of attention, before the rotary positions | `--conv-where qkv` |
| **all** | every linear layer: query, key, value, attention's output, and the three of the feed-forward part | `--conv-where all` |

The paper reports that a model with the qkv version reaches the same loss with 1.33 times less computing, and with
the all version 1.60 times less. Those models were trained from scratch, with 150 million to 2 billion weights.

## What this repo does differently, and why

| The paper | This repo | Why |
|---|---|---|
| Trains new models from scratch on billions of tokens | Fine-tunes the trained SmolLM2-135M for 150 steps on one task | That is what this repo does; it also makes the question narrower (see below) |
| Starts the shared weights `conv_still` at random | Starts them at 0, like `conv_mix` | Then the new layers add nothing at first, and the model starts with exactly SmolLM2's answers |
| Does not say, for the all version, which input makes the weights | Each layer's weights come from that layer's own input | The simplest rule; for query, key and value it is what the paper does |
| Runs fast GPU code that never stores the weights | NumPy and Java on the CPU; the weights are made, used, then made again for the backward step | No GPU here; the CPU version is slower (see the results) |

So this lesson does **not** test the paper's claim. It asks a smaller question: *when a small trained model learns a
new task for a short time, does adding dynamic convolutions help, and what does it cost on a CPU?*

## How to try it

```bash
python train.py --arch dynconv --conv-where qkv --conv-rank 20 --steps 150 --out model_qkv
python train.py --arch dynconv --conv-where all --conv-rank 16 --steps 150 --out model_all
python train.py --arch dynconv --conv-where qkv --conv-static --steps 150 --out model_static   # the static control
```

`--conv-static` gives every token the same weights: the paper's "static convolution" baseline. Comparing it with the
dynamic version shows what the token's own weights add.

The code: the operation is `dyn_conv` in `smalljson/parts/layers/functions.py` (and `Functions.dynConv` in Java),
and the kind is in `smalljson/parts/kinds/dynconv/`. The tests check every gradient against small nudges, check the
output against the paper's own PyTorch code, and check that writing one token at a time gives the same answer as
reading the whole text.

## Results

The comparison runs are under way; this section gets their numbers when all three seeds are done. Each of the four
versions (plain, after Q, K and V, the static control, after every linear layer) fine-tunes SmolLM2 for 150 steps
with seeds 0, 1 and 2, then answers the three test files. The plain model's score on new patterns already moved by
twelve points between two seeds, so one seed cannot rank the versions. The training times come from the runs on a
quiet machine only: the machine was shared during part of seed 1, and that slows a step, not what the model learns.
