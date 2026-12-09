# Lesson 12: Training from scratch

Every lesson so far starts from SmolLM2-135M, a model that already knows English. Training only teaches it one new
job (fine-tuning). This lesson starts from nothing: a model whose weights are random numbers. It has to learn
everything from our messages: which tokens follow which, what a time or a place looks like, and the JSON answer.

## Why it is harder

A trained model has read billions of words. A new model has read nothing. So it needs:

- **much more data.** 3,000 messages are enough to teach SmolLM2 the job, but far too few to teach a new model
  English. `make_data.py` can write as many messages as you like.
- **many more steps,** and a bigger learning rate, because every weight starts far from where it must end up.
- **a smaller model,** so those many steps take minutes instead of days on a CPU.

## The three commands

```bash
python new_model.py --size tiny --out base_tiny                       # random weights, SmolLM2's tokenizer
python make_data.py data_big --train 50000 --train-only --seed 7 \
    --avoid data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
python train.py --data data_big --model base_tiny --lr 1e-3 --batch 32 --steps 3000 --out model_tiny
```

The first command makes a model folder like any other, so `train.py`, `evaluate.py` and `try_model.py` work on it
as they are. `--avoid` keeps the test messages out of the training data. In Java, `new-model` does the same as
`new_model.py`.

## The sizes

| Size | Layers | Numbers per token | Weights | Of which the token table |
|---|---|---|---|---|
| tiny | 4 | 96 | about 5 million | 4.7 million |
| small | 6 | 256 | about 17 million | 12.6 million |
| smollm | 30 | 576 | 135 million | 28 million |

The token table is big because SmolLM2's tokenizer knows 49,152 tokens, and each one gets a row of numbers. A tiny
model is mostly that table.

## How the weights start

Every table starts with small random numbers (spread 0.02), the usual start for models like Llama and SmolLM2. The
norms start at 1, so they change nothing at first. The repo's usual starting weights are made for loading trained
weights over them; for a model that starts from nothing they would make the first scores far too large.

## Results

The runs are under way on an 8-core CPU; this section gets their numbers when every seed is done. The plan:

- **The big test.** 100,000 new messages, none of them in any training file: 50,000 written like the training
  messages, and 50,000 with sentence patterns and places no model trained on. With 50,000 messages a score is
  accurate to under half a point; with the usual 200 it is up to seven points either way.
- **Two sides, three seeds each.** The tiny model from scratch (the three commands above, init and training seeds
  0, 1 and 2), and SmolLM2 fine-tuned for 150 steps (the plain runs of lesson 11, seeds 0, 1 and 2). Both answer the
  100,000 messages and the three usual test files.
- **Dynamic convolutions from scratch.** The tiny model again, with each version of lesson 11 (after Q, K and V; the
  static control; after every linear layer), three seeds each, the same settings as the plain tiny model.

The tiny model's learning rate and step count are a first guess, not tuned yet.
