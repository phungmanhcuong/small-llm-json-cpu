# Teach a small language model one job, on a CPU, in under 10 minutes

[![tests](https://github.com/phungmanhcuong/small-llm-json-cpu/actions/workflows/tests.yml/badge.svg)](https://github.com/phungmanhcuong/small-llm-json-cpu/actions/workflows/tests.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)

A worked example for learning how fine-tuning works. A small ready-made language model
(SmolLM2-135M-Instruct, 135 million weights) learns one narrow job in under 10 minutes, on an 8-core CPU
with no GPU.

- **Every part is in this repo, in plain Python.** The model, the tokenizer, the training loop and the
  tests are written out in readable classes. The only library is NumPy ([`dependencies.txt`](dependencies.txt)):
  even the math that trains the model (the gradients and the optimizer) is written here.
- **Two pages show the key ideas.** [`core/model.py`](smalljson/core/model.py) shows how a language model computes:
  tokens, the embedding, the layers (attention, then feed-forward), the scores, and writing one token at a time.
  [`core/training.py`](smalljson/core/training.py) shows how it learns: the loop, one step, the loss. Every other
  file is one idea, one level down ([code tour](docs/code-tour.md)).
- **Every number comes from the evidence.** The scores on this page come from the files in
  [`runs/`](runs/), and a test fails if the page and the files disagree.

**The job:** turn a short delivery request into fixed JSON fields.

```text
Hi! Please grab eleven parcels from Castle Street. Time: tmrw at quarter to 2 in the afternoon. ASAP please.
-> {"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}
```

To get this right, the model must pick the action from many verbs ("grab" means pickup), turn words into
numbers ("eleven" is 11), turn spoken times into 24-hour times ("quarter to 2 in the afternoon" is 13:45),
and copy the place name exactly.

## The whole project in one picture

```mermaid
flowchart LR
    subgraph data ["1. data"]
        C["code writes 3,400 messages:<br>3,000 to train on, 400 to test"]
        G["Gemini writes 600,<br>code checks each:<br>400 to train on, 200 to test"]
    end
    subgraph train ["2. training"]
        T["fine-tune the<br>pretrained model,<br>under 10 minutes"]
    end
    subgraph test ["3. testing"]
        E["answer the 600 test messages,<br>score strictly"]
    end
    C --> T
    G --> T
    C -.->|test messages| E
    G -.->|test messages| E
    T --> E
    E --> R["results table<br>and lessons"]
```

## What you will see

- **What fine-tuning does.** Before training, the model gets at most 3.5%<!--before/test_new--> of the
  answers fully right. After 7 minutes of training it gets 96.5%<!--r1/test_same--> of familiar-looking
  messages right.
- **Why the test data matters.** Messages with new wording and new place names show what the model really
  learned: the first trained model got only 75.5%<!--r1/test_new--> of those right.
- **How to fix a weakness with data.** More varied training data raised that to 89.0%<!--r2/test_new-->
  (with Gemini's messages) and 92.5%<!--r3/test_new--> (with made-up place names).
- **Three ways to build a model from the same layers:** dense (every layer runs once), looped (some layers
  run twice) and mixture of experts (each word goes to 2 of 4 specialist copies). And why a reshaped model
  must start out giving exactly the old model's answers: our first looped design did not, and it scored
  0.0%<!--loop_v1/test_same-->. The fixed design adds its extra passes through a "gate" that starts at 0,
  so at first they change nothing; it scored 93.0%<!--loop_v2/test_new--> to 96.5%<!--loop_v2/test_same-->.

## Learn it step by step

Nine short lessons, each with diagrams, a "try it" part you can type into Python, and questions to check
yourself. Every example in them is run by the tests, so they cannot go out of date.

| # | Lesson | You will learn |
|---|---|---|
| 1 | [The job](docs/learn/01-the-job.md) | what the model must do, and what fine-tuning means |
| 2 | [The data](docs/learn/02-the-data.md) | training data whose answers are always right; why three test files |
| 3 | [Tokens](docs/learn/03-tokens.md) | how text becomes numbers (BPE) |
| 4 | [Inside the model](docs/learn/04-the-model.md) | embeddings, attention, the feed-forward part, 135 million weights |
| 5 | [Training](docs/learn/05-training.md) | one training step, the loss, the learning rate, the time limit |
| 6 | [Testing](docs/learn/06-testing.md) | writing answers, strict scoring, reading the mistakes |
| 7 | [Three kinds of model](docs/learn/07-model-kinds.md) | dense, looped and mixture of experts |
| 8 | [Experiments and lessons](docs/learn/08-experiments.md) | what the runs showed, and how to read results honestly |
| 9 | [Exercises](docs/learn/09-exercises.md) | change one thing, guess, check |

For the Java version there is one more: [lesson 10, object-oriented programming again](docs/learn/10-oop-in-java.md),
which shows classes, private fields, interfaces and inheritance on the real Java classes (its examples are Java, so
the Python tests do not run them).

Also: a [glossary](docs/glossary.md) of every term, and a [code tour](docs/code-tour.md) that shows where
each idea lives in the code.

## Quick start

You need Python 3.10 or newer. No GPU is needed.

```bash
git clone https://github.com/phungmanhcuong/small-llm-json-cpu.git
cd small-llm-json-cpu
python3 -m venv .venv && .venv/bin/pip install -r dependencies.txt
.venv/bin/python make_data.py data                  # the practice data, in about a second
.venv/bin/python train.py --out model --minutes 9   # downloads the base model once (269 MB)
.venv/bin/python try_model.py model "Pick up 3 boxes from North Gate tomorrow at 5 pm"
```

On Windows, write `.venv\Scripts\python` and `.venv\Scripts\pip` instead of `.venv/bin/...`.

## Results

The share of test messages where the whole JSON answer is exactly right, 200 messages per test file:

- **Same patterns:** new messages built from the training data's sentence patterns and place names.
- **New patterns and places:** sentence patterns and place names the model never saw in training.
- **Gemini-written:** messages written by another language model, in its own words.

<!-- results:start -->
| Run | What it is | Kind | Trained on | Examples seen | Training time | Same patterns | New patterns and places | Gemini-written |
|---|---|---|---|---|---|---|---|---|
| before | the untrained model, with instructions and 2 worked examples in the prompt | dense | nothing | - | - | 1.0% | 3.5% | 2.0% |
| r1 | first training run: code-written data | dense | 3,000 code-written | 880 | 7.1 min | 96.5% | 75.5% | 89.0% |
| r2 | run 1 plus 400 messages written by Gemini | dense | 3,000 code-written + 400 Gemini-written | 880 | 7.0 min | 97.5% | 89.0% | 97.0% |
| r3 | code data v2: made-up place names and more "quarter to" times | dense | 3,000 code-written v2 (made-up places, more "quarter to") | 880 | 6.9 min | 99.0% | 92.5% | 90.0% |
| r4 | both fixes: code data v2 plus the Gemini messages | dense | 3,000 code-written v2 (made-up places, more "quarter to") + 400 Gemini-written | 1,096 | 9.0 min | 100.0% | 81.0% | 99.0% |
| dense_c1 | comparison 1: dense | dense | 3,000 code-written + 400 Gemini-written | 1,088 | 8.9 min | 99.0% | 83.5% | 97.5% |
| loop_v1 | comparison 1: first looped design (it failed) | loop v1 (half the layers x 2) | 3,000 code-written + 400 Gemini-written | 936 | 7.2 min | 0.0% | 0.0% | 0.0% |
| moe_c1 | comparison 1: mixture of experts | moe | 3,000 code-written + 400 Gemini-written | 560 | 9.0 min | 95.5% | 89.0% | 93.5% |
| dense_c2 | comparison 2 (fixed code): dense | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 8.5 min | 99.0% | 95.5% | 95.5% |
| loop_v2 | comparison 2 (fixed code): gated looped design | loop v2 (gated) | 3,000 code-written + 400 Gemini-written | 712 | 8.4 min | 96.5% | 93.0% | 96.0% |
| moe_c2 | comparison 2 (fixed code): mixture of experts | moe | 3,000 code-written + 400 Gemini-written | 776 | 8.5 min | 97.0% | 83.5% | 95.5% |
| dense_c3 | comparison 3 (NumPy, no PyTorch): dense | dense | 3,000 code-written + 400 Gemini-written | 744 | 8.5 min | 95.0% | 84.5% | 98.0% |
| loop_c3 | comparison 3 (NumPy, no PyTorch): gated looped design | loop v2 (gated) | 3,000 code-written + 400 Gemini-written | 544 | 8.5 min | 94.5% | 91.5% | 94.5% |
| moe_c3 | comparison 3 (NumPy, no PyTorch): mixture of experts | moe | 3,000 code-written + 400 Gemini-written | 584 | 8.5 min | 95.0% | 74.0% | 90.5% |
| dense_java | comparison 3 in Java (the java/ folder): dense | dense | 3,000 code-written + 400 Gemini-written | 664 | 8.5 min | 98.5% | 92.5% | 97.5% |
| loop_java | comparison 3 in Java (the java/ folder): gated looped design | loop v2 (gated) | 3,000 code-written + 400 Gemini-written | 528 | 8.5 min | 93.5% | 91.5% | 94.5% |
| moe_java | comparison 3 in Java (the java/ folder): mixture of experts | moe | 3,000 code-written + 400 Gemini-written | 488 | 8.4 min | 92.5% | 89.5% | 90.5% |
<!-- results:end -->

- All runs trained on the same server: 8 ARM cores (AWS t4g.2xlarge), no GPU
  ([`runs/environment.txt`](runs/environment.txt)).
- "Training time" is the training loop, by the script's own clock. Loading and saving the model take a few
  seconds more.
- "Examples seen" is how many training examples a run used: 8 per step, for as many steps as fit in its time.
  So r1 used 880<!--r1/examples--> of its 3,000 examples, each one once.
- Each run was done once, so differences of a few points can be chance.
- The evidence for each run is in `runs/<run>/`: `run.json` (the settings, and the loss and time of every
  step), `predictions_*.jsonl` (every answer the model gave) and `summary_strict.json` (the scores).
  `python3 make_results.py` rebuilds this table from those files.
- These runs used version 0.1 of the code, which used the `transformers` library. Version 0.2 gives the
  same answers with its own code (see [CHANGELOG.md](CHANGELOG.md)).

## Try the trained model on your computer

You need Python 3.10 or newer and about 2 GB of free disk space. No GPU is needed.

The models are in [release v0.1.0](https://github.com/phungmanhcuong/small-llm-json-cpu/releases/tag/v0.1.0):
one of each kind, with the scores of the exact files you download.

**1. Get the code and install NumPy**

```bash
git clone https://github.com/phungmanhcuong/small-llm-json-cpu.git
cd small-llm-json-cpu
python3 -m venv .venv
.venv/bin/pip install -r dependencies.txt
```

**2. Download a model from the latest release and check it**

The release has one model of each kind: `small-llm-json-dense.zip`, `small-llm-json-loop.zip` and
`small-llm-json-moe.zip`. These steps use the dense one.

```bash
curl -LO https://github.com/phungmanhcuong/small-llm-json-cpu/releases/latest/download/small-llm-json-dense.zip
curl -LO https://github.com/phungmanhcuong/small-llm-json-cpu/releases/latest/download/SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt --ignore-missing     # on Linux: sha256sum -c SHA256SUMS.txt --ignore-missing
unzip small-llm-json-dense.zip                       # makes the folder small-llm-json-dense/
```

The check must print `small-llm-json-dense.zip: OK`. If it does not, the download is broken: download it
again.

**3. Try it on your own messages**

```bash
.venv/bin/python try_model.py small-llm-json-dense "Hi, can you pick up 3 boxes from North Gate tomorrow at 5 pm?"
.venv/bin/python try_model.py small-llm-json-dense     # or type messages, one per line; Ctrl-D to stop
```

It prints the JSON and how long the answer took.

**4. Run the same test as in the results table**

```bash
.venv/bin/python make_data.py data
.venv/bin/python evaluate.py --model small-llm-json-dense --out my_results \
    --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

Your numbers should match the release notes: the model and the test files are the same, and the model picks
its answers without any randomness. Every answer it gave is in `my_results/predictions_*.jsonl`.

## Train it yourself

```bash
.venv/bin/python make_data.py data                     # the practice data: the same bytes every time
.venv/bin/python train.py --data data --speedtest 6    # seconds per training step on this machine
.venv/bin/python train.py --data data --extra gemini/gemini_train.jsonl --out model --steps 110 --minutes 9
.venv/bin/python evaluate.py --model model --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
.venv/bin/python evaluate.py --before --out results_before --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

- **The base model** is downloaded the first time it is needed, from a fixed revision on Hugging Face, and
  each file is checked against its SHA-256 fingerprint. It is kept in `~/.cache/smalljson`; set
  `SMALLJSON_CACHE` to keep it somewhere else.
- **Time limit.** Choose `--steps` so that steps times seconds per step stays under your limit. `--minutes`
  is a safety stop: training stops before a step that would probably end after it, judged by how long the
  last step took. So a run can end a few seconds over (the MoE run here took
  541.7<!--moe_c1/seconds--> seconds with a 9-minute stop), but never by a whole step.
- **Same time for every kind.** `--schedule time --minutes 8.5` lets the learning rate fall with the clock
  and trains until the time is up, so no speed test is needed.
- **Kind of model.** `--arch dense` (the default), `--arch loop` or `--arch moe`; see
  [lesson 7](docs/learn/07-model-kinds.md). Each kind runs at its own speed.
- **Faster steps (dense only).** `--train-layers N` trains only the top N of the 30 layers.
- **Run 3's data** (made-up place names, more "quarter to" times) came from commit `72af97b`:
  `python3 make_data.py data_v2 --train-only --seed 20261207 --varied-places 0.5 --quarter-to 0.2 --avoid data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl`.
  The current code also uses 19:45 for "quarter to" times, so it writes slightly different bytes.

## The Java version

The folder [`java/`](java/) holds the same project in Java 17, with no libraries: each script is a job of one Java
command (see the [Java guide](java/README.md)). It has the same layout as the Python code: two pages,
[`Model.java`](java/llm/src/main/java/smalljson/core/Model.java) (how the model computes) and
[`Training.java`](java/llm/src/main/java/smalljson/core/Training.java) (how it learns); then the parts they
connect, one file per idea; then the jobs and files around them. Its tests check it against what the Python version made: the same
data files byte for byte, the Gemini checker's exact verdicts, Hugging Face's token numbers and scores, and
PyTorch's losses, gradients and weights after two training steps.

On the training server, Java gave the recorded answer of the three v0.1.0 release models to all 1,800 test
messages; none differed. The runs ending in `_java` in the [results table](#results) repeat comparison 3 with the
Java version and the same settings:

| Kind | Seconds per training step, NumPy and Java | Examples seen, NumPy and Java | Right on new patterns, NumPy and Java |
|---|---|---|---|
| dense | 5.46<!--dense_c3/sec_per_step-->, 6.13<!--dense_java/sec_per_step--> | 744<!--dense_c3/examples-->, 664<!--dense_java/examples--> | 84.5%<!--dense_c3/test_new-->, 92.5%<!--dense_java/test_new--> |
| gated looped | 7.54<!--loop_c3/sec_per_step-->, 7.68<!--loop_java/sec_per_step--> | 544<!--loop_c3/examples-->, 528<!--loop_java/examples--> | 91.5%<!--loop_c3/test_new-->, 91.5%<!--loop_java/test_new--> |
| mixture of experts | 6.96<!--moe_c3/sec_per_step-->, 8.30<!--moe_java/sec_per_step--> | 584<!--moe_c3/examples-->, 488<!--moe_java/examples--> | 74.0%<!--moe_c3/test_new-->, 89.5%<!--moe_java/test_new--> |

Java trained a little slower, so it saw fewer examples in the same 8.5 minutes. Its scores on new patterns came
out as high or higher, but by no more than chance can explain: in [lesson 8](docs/learn/08-experiments.md),
changing the start weights by 1 part in 10,000 moved one model from 82.0%<!--check_same_steps/test_new--> to
96.0%<!--check_nudge_2/test_new--> on the same test. Java does the same math as NumPy but adds numbers up in
another order, so each Java run is a new try of the same experiment, not a copy of a Python run.

## What is in this repository

| Path | What it holds |
|---|---|
| [`smalljson/`](smalljson/) | all the code: `core/` (the two pages), `parts/` (one file per idea), `support/` (files and data), `math/` (tensors) ([code tour](docs/code-tour.md)) |
| `make_data.py` | writes the practice data; code picks each answer first |
| `gemini_data.py`, [`gemini/`](gemini/) | the 600 Gemini-written messages and the code that checked them |
| `train.py` | fine-tunes the model on a CPU, within a time limit |
| `evaluate.py` | tests a model; `--rescore` scores saved answers again |
| `try_model.py` | turns your own messages into JSON |
| `export_model.py` | packs a model for the release, with 16-bit weights |
| `make_results.py` | builds the results table and the training charts from `runs/` |
| [`runs/`](runs/) | the evidence behind every number |
| [`docs/`](docs/) | the lessons, the glossary and the code tour |
| [`tests/`](tests/) | the tests, run on every push; no download needed |
| [`dependencies.txt`](dependencies.txt) | the one library the project needs: NumPy |
| [`java/`](java/) | the same project in Java 17, with no libraries: each script is a job of one Java command ([Java guide](java/README.md)) |

## Limits

- One small model, one narrow task and mostly synthetic data. This teaches the method; it is not a product.
- Each run was done once, so small differences can be chance.
- Some choices (which data to use next, which models to publish) were made by looking at test scores. Keeping
  whatever does best on the test files slowly fits those choices to the test files' quirks, so the best scores
  here are slightly too optimistic. A separate validation file, used like a practice exam for such choices,
  would keep the test files for the final score only.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) has the setup and the checks. Security: [SECURITY.md](SECURITY.md).

## Credits and license

- Code: [Apache-2.0](LICENSE).
- Model: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging
  Face (Apache-2.0); paper: Ben Allal et al., 2025, [arXiv:2502.02737](https://arxiv.org/abs/2502.02737).
  Its tokenizer file is in `tests/fixtures/` for the tests.
- The Gemini-written messages: see [gemini/README.md](gemini/README.md).
- History of changes: [CHANGELOG.md](CHANGELOG.md).
