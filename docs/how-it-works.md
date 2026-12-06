# How it works

Three steps: make the data, train, test. This page explains each one and shows how to check any
number in the results yourself.

## 1. The data

**Code writes the answer first, then the message** (`make_data.py`):

1. It picks a random answer: an action (pickup, delivery, return or cancel), an item, a number from 1
   to 20, a day, a time between 08:00 and 19:45 in 15-minute steps, a place, and urgent (30% of the
   time).
2. It writes a message that says exactly that answer. It fills one of 24 sentence patterns with
   words chosen at random: several verbs for each action ("grab" means pickup), numbers as digits or
   words ("a dozen" is 12), spoken times ("half past 5 in the evening" is 17:30), and days as names,
   short forms ("Fri"), "today" or "tomorrow".
3. It adds variety: sometimes a greeting, an urgency phrase or a thank-you; some messages are all
   lower case.

Because the answer comes first, every answer is right by construction. The same seed gives the same
bytes every time, and no message appears twice in any file, even with different capital letters or
without its final full stop.

**Three test files** (200 messages each):

| File | What it holds | What it shows |
|---|---|---|
| `data/test_same.jsonl` | new messages built from the training data's sentence patterns and place names | whether the model learned the job on familiar-looking text |
| `data/test_new.jsonl` | 8 sentence patterns and 6 place names that never appear in training | whether it learned the job, or only memorised patterns and names |
| `gemini/gemini_test.jsonl` | messages written by Gemini, in its own words | how it does on wording that no code template produced |

**The Gemini-written messages** (`gemini_data.py`): code picked 600 answers, Gemini wrote one message
per answer, and code checked each message. The place must be there, the number must stand next to
the item, the time must mean the right time, exactly one day must be named, a word for the right
action must appear, and urgency words must appear only when the answer says urgent. All 600 passed;
400 are for training and 200 for testing. To make sure the checker is not too loose, each message
was also paired with another message's answer, and the checker rejected all 600 of those wrong
pairs. More in [gemini/README.md](../gemini/README.md).

## 2. What the model sees

Each training example is one message and its answer, in the chat format SmolLM2 was trained with:

```text
<|im_start|>user
Turn this request into JSON: Hi! Please grab eleven parcels from Castle Street. ...<|im_end|>
<|im_start|>assistant
{"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}<|im_end|>
```

The untrained model has never seen this request, so for a fair "before" score it also gets
instructions that list the fields, and two worked examples (`INSTRUCTIONS` in `common.py`).

## 3. Training

`train.py` changes the model's weights so that the right answer becomes more likely:

- **Only the answer is scored.** The message tokens get no score, so the model learns to write
  answers, not to repeat messages. The output layer runs only where a token is scored, which saves
  time.
- **Batches of 8 messages.** Every weight is trained, unless `--train-layers N` limits training to the
  top N layers (dense models only).
- **Learning rate 2e-4 (AdamW).** It rises over the first 5 steps, then falls in a straight line to 10%
  of its peak by the last planned step. With `--schedule time` it falls with the clock instead: it
  reaches 10% at the time limit, and training runs until then. That gives several kinds of model the
  same training time without guessing their speed.
- **32-bit numbers on the CPU.** The training server has no bfloat16 instructions
  ([`runs/environment.txt`](../runs/environment.txt)).
- **A time limit.** Before each step, the script checks its own clock and stops if that step would
  probably end after `--minutes`, judged by how long the last step took. A run can therefore end a
  few seconds over the limit, but not by a whole step.
- **A full record.** `run.json` keeps the settings, and the loss, seconds, tokens and learning rate
  of every step.
- **Mixture-of-experts models** also get a small load-balancing loss (weight 0.01), which keeps their
  experts evenly used.

## 4. Testing

`evaluate.py` asks the model to answer every test message:

- **No randomness.** The model always takes its most likely next token, so the same model gives the
  same answers every time. It writes at most 72 tokens and stops at the end marker.
- **A strict rule.** An answer counts only if it is exactly one JSON object, with no other words, and
  every field has the right value and the right type: `1` is not accepted for `true`.
- **Scores.** The share of fully right answers, the share of valid JSON, and each field on its own.
- **Every answer is saved** in `predictions_*.jsonl`, next to the right answer.

An earlier version of the scorer accepted JSON inside extra words and treated `1` as `true`. All
saved answers were scored again with the strict rule, and every number stayed the same.

## 5. Check a number yourself

Each run's folder in [`runs/`](../runs/) holds every answer the model gave. To score them again
without the model:

```bash
python3 evaluate.py --rescore runs/r2       # prints the exact-match score for each test file
python3 make_results.py --check             # checks that the README table matches runs/
```

The scores depend only on the saved answers and the test files, so anyone can recompute them.
