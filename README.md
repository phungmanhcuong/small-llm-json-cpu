# Teach a small language model one job, on a CPU, in under 10 minutes

A worked example for learning how fine-tuning works. We take a small ready-made language model
(SmolLM2-135M-Instruct, 135 million weights), teach it one narrow job, and measure how well it
learned. Everything runs on an 8-core ARM server with no GPU.

**The job:** turn a short delivery request into fixed JSON fields.

```text
Hi! Please grab eleven parcels from Castle Street. Time: tmrw at quarter to 2 in the afternoon. ASAP please.
-> {"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}
```

The model has to do several small things at once: pick the action from different verbs ("grab" means
pickup), turn words into numbers ("eleven"), turn spoken times into 24-hour times ("quarter to 2 in
the afternoon" is 13:45), and copy the place name exactly.

## The three steps

1. **Make the data** (`make_data.py`). Code picks an answer first, then writes a message that says
   it, so every answer is right by construction. It writes three files:
   - `train.jsonl` (3,000 rows): what the model learns from;
   - `test_same.jsonl` (200 rows): new messages built from the same sentence patterns and places;
   - `test_new.jsonl` (200 rows): sentence patterns and place names the model never saw. This file
     shows whether it learned the job or only memorised the patterns.
2. **Train** (`train.py`). The model reads each message and its answer, and the training changes its
   weights so the answer becomes more likely. Only the answer is scored, not the message: the model
   should learn to write answers, not to repeat requests. A clock stops training before the time
   limit.
3. **Test** (`evaluate.py`). The model writes an answer for every test message. An answer counts as
   right only if the whole JSON matches. The untrained model is tested too, with instructions and two
   worked examples in its prompt, so "before" and "after" can be compared fairly.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install torch transformers
.venv/bin/python make_data.py data
.venv/bin/python train.py --data data --speedtest 6                  # how long one step takes here
.venv/bin/python train.py --data data --out model --steps 110 --minutes 9
.venv/bin/python evaluate.py --model model --tests data/test_same.jsonl data/test_new.jsonl
.venv/bin/python evaluate.py --before --out results_before --tests data/test_same.jsonl data/test_new.jsonl
```

`--train-layers N` trains only the top N of the model's 30 blocks: each step is faster, so more
examples fit in the same time.

## Three kinds of model: dense, looped, mixture-of-experts

`train.py --arch` picks how the pretrained model is arranged before training (`architectures.py`):

| `--arch` | What it does | At the start of training |
|---|---|---|
| `dense` (default) | the model as it comes: 30 different layers, each used once | the pretrained model |
| `loop` | keeps all 30 layers, then runs the top 15 a second time with the same weights; each extra pass is scaled by a learned gate that starts at 0 | exactly the dense model's answers; training decides how much the extra passes count |
| `moe` | in every second layer, the feed-forward part becomes 4 copies ("experts"); a small router sends each token to 2 of them | exactly the dense model's answers: the 2 chosen copies are equal and their weights add up to 1 |

```bash
.venv/bin/python train.py --arch loop --out model_loop --steps 110 --minutes 9
.venv/bin/python train.py --arch moe  --out model_moe  --steps 80  --minutes 9
```

A first looped design kept every second layer and ran that stack twice. It scrambled what the
pretrained model knew (the loss started at 20 instead of 2) and scored 0% after 7 minutes of
training: see `runs/loop_v1`. The gated design above replaced it.

Each kind runs at a different speed, so measure it first with `--speedtest 6` and set `--steps` so
training ends before the time limit. `evaluate.py` and `try_model.py` work the same for all three.

## Download the trained model and test it on your computer

You need Python 3.10 or newer and about 2 GB of free disk space. No GPU is needed.

**1. Get the code and install the two libraries**

```bash
git clone https://github.com/phungmanhcuong/small-llm-json-cpu.git
cd small-llm-json-cpu
python3 -m venv .venv
.venv/bin/pip install torch transformers
```

On Windows, write `.venv\Scripts\python` and `.venv\Scripts\pip` instead of `.venv/bin/...`.

**2. Download a model from the latest release and check it**

The release has one model of each kind: `small-llm-json-dense.zip`, `small-llm-json-loop.zip` and
`small-llm-json-moe.zip` (see the results below). These steps use the dense one.

```bash
curl -LO https://github.com/phungmanhcuong/small-llm-json-cpu/releases/latest/download/small-llm-json-dense.zip
curl -LO https://github.com/phungmanhcuong/small-llm-json-cpu/releases/latest/download/SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt --ignore-missing     # on Linux: sha256sum -c SHA256SUMS.txt --ignore-missing
unzip small-llm-json-dense.zip                       # makes the folder small-llm-json-dense/
```

The check must print `small-llm-json-dense.zip: OK`. If it does not, the download is broken:
download it again.

**3. Try it on your own messages**

```bash
.venv/bin/python try_model.py small-llm-json-dense "Hi, can you pick up 3 boxes from North Gate tomorrow at 5 pm?"
.venv/bin/python try_model.py small-llm-json-dense     # or type messages, one per line; Ctrl-D to stop
```

It prints the JSON and how long the answer took (about a second on a laptop).

**4. Run the same test as in the results table**

```bash
.venv/bin/python make_data.py data
.venv/bin/python evaluate.py --model small-llm-json-dense --out my_results \
    --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

Your numbers should match the table below: the model and the test files are the same, and the
answers are chosen without any randomness. The wrong answers are in `my_results/predictions_*.jsonl`.

## Results

Share of test messages where the whole JSON answer is exactly right (200 messages per test file).
Every run trains on the desk server's CPU: 8 ARM cores (AWS t4g.2xlarge, Neoverse-N1), no GPU.
"Training time" is the training loop by the script's own clock; loading and saving the model take a
few seconds more.

<!-- results:start -->
| Run | Kind | Trained on | Examples seen | Training time | Same patterns | New patterns and places | Gemini-written |
|---|---|---|---|---|---|---|---|
| before | dense | none (instructions and 2 examples in the prompt) | - | - | 1.0% | 3.5% | 2.0% |
| dense_c1 | dense | 3,000 code-written + 400 Gemini-written | 1,088 | 8.9 min | 99.0% | 83.5% | 97.5% |
| loop_v1 | loop v1 (half the layers x 2) | 3,000 code-written + 400 Gemini-written | 936 | 7.2 min | 0.0% | 0.0% | 0.0% |
| r1 | dense | 3,000 code-written | 880 | 7.1 min | 96.5% | 75.5% | 89.0% |
| r2 | dense | 3,000 code-written + 400 Gemini-written | 880 | 7.0 min | 97.5% | 89.0% | 97.0% |
| r3 | dense | 3,000 code-written v2 (made-up places, more "quarter to") | 880 | 6.9 min | 99.0% | 92.5% | 90.0% |
<!-- results:end -->

Every number comes from the files in [`runs/`](runs/): `run.json` holds the settings, the loss at
every step and the time; `predictions_*.jsonl` holds every answer the model gave; and
`summary_strict.json` holds the scores. `python3 make_results.py` rebuilds this table from those
files, and a test fails if the table and the files disagree. Each run was done once, so differences
of a few points can be chance.
