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

## Results

Filled in as the runs finish; see the next section.
