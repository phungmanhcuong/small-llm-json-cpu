# Lesson 8: Experiments and lessons

**You will learn:** what the training runs showed, in the order we learned it, and how to read results
honestly.

The evidence for each run is in [`runs/`](../../runs/). Each run was done once, so treat small differences
with care. All the runs at a glance (the same table as in the README, built from `runs/`):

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
| check_same_steps | check: NumPy with exactly the 139 steps and learning rates of dense_c2 | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 12.1 min | 99.0% | 82.0% | 97.5% |
| check_same_steps_pytorch | check: PyTorch with the same 139 steps (version 0.2 before NumPy) | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 8.9 min | 98.5% | 93.5% | 97.5% |
| check_nudge_1 | check: NumPy, same steps, start weights changed by 1 part in 10,000 | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 12.9 min | 99.5% | 92.5% | 97.5% |
| check_nudge_2 | check: as above, with other random changes | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 12.8 min | 99.0% | 96.0% | 98.5% |
| check_nudge_pytorch | check: PyTorch, same steps, start weights changed by 1 part in 10,000 | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 8.8 min | 99.0% | 93.5% | 97.5% |
| check_exact_math | check: NumPy, same steps, every number in 64 bits (the exact math) | dense | 3,000 code-written + 400 Gemini-written | 1,112 | 22.0 min | 98.5% | 81.5% | 98.0% |
<!-- results:end -->

Two rows are not a clean test of one change. Between runs, several things changed at once: the code-written
data (version 1 or 2), whether the 400 Gemini messages were added, how many examples the run saw, how far
the learning rate had fallen when it stopped, and, for comparisons 2 and 3, the code. And each run used one
seed.

Each test file has 200 messages, so one message is worth 0.5 percentage points. For example, `dense_c2` got
95.5%<!--dense_c2/gemini_test--> of the Gemini-written messages right and `loop_v2` got
96.0%<!--loop_v2/gemini_test-->: that is one message.

The runs in the order they were made (an arrow means "came next", not "used the same data"):

```mermaid
flowchart LR
    B["before:<br>untrained"] --> R1["r1: first run"]
    R1 --> R2["r2: + Gemini messages"]
    R1 --> R3["r3: data v2"]
    R2 --> R4["r4: both fixes"]
    R3 --> R4
    R4 --> C1["comparison 1:<br>dense, loop v1, MoE"]
    C1 --> C2["comparison 2, fixed code:<br>dense, gated loop, MoE"]
```

## 1. Fine-tuning works fast, even on a CPU

Before training, the model got 1.0%<!--before/test_same-->, 3.5%<!--before/test_new--> and
2.0%<!--before/gemini_test--> of the three test files fully right, even with instructions and two worked
examples. After 7.1<!--r1/minutes--> minutes of training (`r1`), it got 96.5%<!--r1/test_same--> of the
familiar-looking messages right.

## 2. A test with new wording shows what the model really learned

`r1` got 96.5%<!--r1/test_same--> of familiar-looking messages right, but only 75.5%<!--r1/test_new--> of
messages with new sentence patterns and new place names. Its mistakes there
([`runs/r1/predictions_test_new.jsonl`](../../runs/r1/predictions_test_new.jsonl)):

- **New place names.** It wrote "Lantern Lane" with a space in front 27 times, and put the training place
  "Oak Grove" where the message said "Orchard Rise" 10 times. It had memorised the training places instead
  of learning to copy any name.
- **"Quarter to" times.** It was often one hour off: "quarter to 2 in the afternoon" became 12:45 instead
  of 13:45.

## 3. Fix a weakness with data, and test each fix on its own

- **`r2` added 400 messages written by Gemini.** On new patterns and places it reached
  89.0%<!--r2/test_new-->, and on Gemini-written messages 97.0%<!--r2/gemini_test-->.
- **`r3` used made-up place names and more "quarter to" times.** On new patterns and places it reached
  92.5%<!--r3/test_new-->, but only 90.0%<!--r3/gemini_test--> on Gemini-written messages.
- **`r4` combined both fixes.** It got 100.0%<!--r4/test_same--> of familiar-looking messages and
  99.0%<!--r4/gemini_test--> of Gemini-written ones right, but only 81.0%<!--r4/test_new--> of new patterns
  and places: lower than either fix alone. Section 4 below looks at why.

Each fix helped most with the weakness it targeted. That is only visible because they were tested one at a
time.

## 4. A guess that the next run disproved

After comparison 1, the two dense runs that trained on about a quarter more examples (`dense_c1` and `r4`)
got fewer new place names right than `r2`, which also had the Gemini messages but saw fewer examples (the
numbers are below). The guess: longer training makes the model memorise the 24 training places.
Comparison 2 disproved it: `dense_c2` trained on the most examples, 1,112<!--dense_c2/examples-->, and did
best on new patterns and places: 95.5%<!--dense_c2/test_new-->.

A better fit for the dense runs is the learning rate at the end:

- `dense_c1` and `r4` hit the time limit before their schedule finished, so their learning rate ended at
  19.3%<!--dense_c1/last_lr--> and 18.7%<!--r4/last_lr--> of its peak. They got
  85.0%<!--dense_c1/test_new/place--> and 81.0%<!--r4/test_new/place--> of new place names right.
- `r2` and `dense_c2` trained on the same data (code-written plus Gemini messages), and their rate fell to
  10.8%<!--r2/last_lr--> and 10.8%<!--dense_c2/last_lr-->. They got 92.5%<!--r2/test_new/place--> and
  96.0%<!--dense_c2/test_new/place--> of new place names right.
- `r1` also ended at 10.8%<!--r1/last_lr-->, but got only 80.5%<!--r1/test_new/place-->: it had no Gemini
  messages, so it is not a fair comparison.

But the mixture-of-experts runs do not fit. `moe_c1` ended at 15.3%<!--moe_c1/last_lr--> and got
95.0%<!--moe_c1/test_new/place--> of new place names right; `moe_c2` ended at 11.9%<!--moe_c2/last_lr-->
and got only 87.5%<!--moe_c2/test_new/place-->. Each setting was run once, so the learning-rate explanation
is likely for dense, not proven. Repeating runs with different random seeds would settle it.

The lesson: write a guess down, then let the next run test it.

## 5. When you change a model's shape, keep its answers at the start

- **The first looped design failed.** It dropped half the layers and ran the rest twice (`loop_v1`). Its
  loss started at 20.3999<!--loop_v1/loss@1--> instead of 1.9316<!--dense_c1/loss@1-->, and after
  7.2<!--loop_v1/minutes--> minutes it scored 0.0%<!--loop_v1/test_same--> on all three tests.
- **The gated looped design works.** It keeps all 30 layers and adds 15 extra passes whose gates start at
  0, so it starts with exactly the dense model's answers. With a limit of 8.5 minutes (`loop_v2` trained
  for 8.4<!--loop_v2/minutes-->) it got
  96.5%<!--loop_v2/test_same-->, 93.0%<!--loop_v2/test_new--> and 96.0%<!--loop_v2/gemini_test--> of the
  three test files right, although it saw only 712<!--loop_v2/examples--> examples: each of its steps runs
  45 layer passes instead of 30.
- **The mixture of experts also starts with the dense answers.** With the same limit (`moe_c2` trained for
  8.5<!--moe_c2/minutes-->) it got
  97.0%<!--moe_c2/test_same-->, 83.5%<!--moe_c2/test_new--> and 95.5%<!--moe_c2/gemini_test--> right.

With the same training time, dense did best on new patterns and places, and the gated looped model on
Gemini-written messages. One run each, so these gaps may be chance. How each kind works:
[lesson 7](07-model-kinds.md).

## 6. A fix from a code review made the experts about a third faster

A Gemini review of the code noticed that the padding at the end of short messages also went through the
experts. After the fix, a mixture-of-experts training step took 5.26<!--moe_c2/sec_per_step--> seconds
instead of 7.74<!--moe_c1/sec_per_step-->. Dense steps went from 3.94<!--dense_c1/sec_per_step--> to
3.66<!--dense_c2/sec_per_step--> seconds, from a fix both kinds share (no generation cache during
training). So in about the same time, the experts saw 776<!--moe_c2/examples--> examples instead of
560<!--moe_c1/examples-->.

## 7. Check the checks

Several checks written for this project were wrong at first:

- The checker for Gemini's messages dropped 31 good messages, because it did not accept forms like
  "4:00 pm" or "delivered". It now accepts them, and a test covers those cases.
- One test compared a value with itself, so it could never fail. It was replaced.
- A test for the looped model's cache passed even on deliberately broken code, because it compared the
  final words instead of the scores. It now compares the scores.
- The first check for numbers in these docs only asked whether a number appeared anywhere in the evidence.
  So a planted wrong number passed, because it matched another score. Each number now carries a hidden tag
  that names its exact source, and a test compares the two.
- The docs said the Gemini checker rejected "all 600" wrong pairs. Rebuilding the checker for version 0.2
  showed that one of the 600 shuffled pairs was a message with its own answer: there were 599 wrong pairs,
  and the checker rejected all of them.

Every test added since then was also run once on deliberately broken code, to show that it can fail.

## 8. A short speed test is only a rough guide

A 6-step speed test said 3.39<!--speed_c1/dense/speed--> seconds per step for dense; the real run averaged
3.94<!--dense_c1/sec_per_step--> seconds. For the first looped design it said
4.33<!--speed_c1/loop/speed--> seconds; the real run averaged 3.70<!--loop_v1/sec_per_step-->. Planning
the number of steps from such a test gave unequal training times. The fix was to let the learning rate
fall with the clock instead (`--schedule time`), so every kind trains for the same minutes.

## 9. Without PyTorch: the same answers, slower training, and a lesson about chance

Version 0.2 dropped PyTorch: the math is written in this repo, on NumPy ([lesson 5](05-training.md)). Two
checks on the training server:

- **The same answers.** The three release models were trained with PyTorch. Loaded by the NumPy code, they
  wrote the recorded answer to all 1,800 test messages, and took 815 seconds instead of 808.
- **Slower training.** Comparison 3 trained the three kinds again, with the settings of comparison 2: the same
  data, the same examples in the same order, and 8.5 minutes each. But each step took longer, so each run
  stopped earlier:

| Kind | Seconds per step: PyTorch, NumPy | Examples seen: PyTorch, NumPy | Right on new patterns: PyTorch, NumPy |
|---|---|---|---|
| dense | 3.66<!--dense_c2/sec_per_step-->, 5.46<!--dense_c3/sec_per_step--> | 1,112<!--dense_c2/examples-->, 744<!--dense_c3/examples--> | 95.5%<!--dense_c2/test_new-->, 84.5%<!--dense_c3/test_new--> |
| gated looped | 5.69<!--loop_v2/sec_per_step-->, 7.54<!--loop_c3/sec_per_step--> | 712<!--loop_v2/examples-->, 544<!--loop_c3/examples--> | 93.0%<!--loop_v2/test_new-->, 91.5%<!--loop_c3/test_new--> |
| mixture of experts | 5.26<!--moe_c2/sec_per_step-->, 6.96<!--moe_c3/sec_per_step--> | 776<!--moe_c2/examples-->, 584<!--moe_c3/examples--> | 83.5%<!--moe_c2/test_new-->, 74.0%<!--moe_c3/test_new--> |

The learning rate falls with the clock (`--schedule time`), so the NumPy runs did not just stop earlier: their
rate also fell faster per step. At step 93, the PyTorch dense run was still at 41% of the peak rate; the NumPy
run ended there, at 13%.

**Did the shorter training cause the lower scores on new patterns? The checks say no.** A check trained dense
with NumPy for exactly the 139 steps and learning rates that PyTorch had used. It still got only
82.0%<!--check_same_steps/test_new--> of the new patterns right, against 93.5%<!--check_same_steps_pytorch/test_new-->
for PyTorch with the same steps. So more checks, all with those same steps:

| Check | Right on new patterns |
|---|---|
| NumPy, start weights changed by 1 part in 10,000 | 92.5%<!--check_nudge_1/test_new--> |
| NumPy, the same with other random changes | 96.0%<!--check_nudge_2/test_new--> |
| NumPy, every number in 64 bits (the exact math) | 81.5%<!--check_exact_math/test_new--> |
| PyTorch, start weights changed by 1 part in 10,000 | 93.5%<!--check_nudge_pytorch/test_new--> |

What they show:

- **A change far too small to matter moved NumPy from 82.0%<!--check_same_steps/test_new--> to
  96.0%<!--check_nudge_2/test_new-->.** So the gap was the luck of one training run, not a weaker engine.
- **The exact math lands where plain NumPy did.** NumPy's gradients were also about 20 times closer to the exact
  ones than PyTorch's ([`runs/check_gradients.txt`](../../runs/check_gradients.txt)). PyTorch's
  93.5%<!--check_same_steps_pytorch/test_new--> did not come from being more correct.
- **One new place name decides most of it.** "Orchard Rise" is in 37 of the 200 new-pattern messages, and was
  never in the training data. A model either learns to copy it or not, and tiny differences decide which.

So one run per setting cannot rank two engines, or two kinds of model. That takes several runs with small
changes, and a look at how far their scores spread.

## What these lessons cannot show

- They come from one model, one narrow task and one run per setting.
- Some choices (which data to use next, which models to publish) were made by looking at test scores.
  Keeping whatever does best on the test files slowly fits those choices to the test files' quirks, so the
  best scores here are slightly too optimistic. A separate validation file, used like a practice exam for
  such choices, would keep the test files for the final score only.

Next: [Lesson 9, exercises](09-exercises.md)
