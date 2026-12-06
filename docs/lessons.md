# Lessons

What the runs showed, in the order we learned it. Run names match the results table in the
[README](../README.md); the evidence for each one is in [`runs/`](../runs/). Each run was done once,
so treat small differences with care.

## 1. Fine-tuning works fast, even on a CPU

Before training, the model got 1.0%<!--before/test_same-->, 3.5%<!--before/test_new--> and 2.0%<!--before/gemini_test--> of the three test files fully right, even with
instructions and two worked examples. After 7.1<!--r1/minutes--> minutes of training (`r1`), it got 96.5%<!--r1/test_same--> of the
familiar-looking messages right.

## 2. A test with new wording shows what the model really learned

`r1` got 96.5%<!--r1/test_same--> of familiar-looking messages right, but only 75.5%<!--r1/test_new--> of messages with new sentence
patterns and new place names. Its mistakes there
([`runs/r1/predictions_test_new.jsonl`](../runs/r1/predictions_test_new.jsonl)):

- **New place names.** It wrote "Lantern Lane" with a space in front 27 times, and put the training
  place "Oak Grove" where the message said "Orchard Rise" 10 times. It had memorised the training
  places instead of learning to copy any name.
- **"Quarter to" times.** It was often one hour off: "quarter to 2 in the afternoon" became 12:45
  instead of 13:45.

## 3. Fix a weakness with data, and test each fix on its own

- **`r2` added 400 messages written by Gemini.** On new patterns and places it reached 89.0%<!--r2/test_new-->, and on
  Gemini-written messages 97.0%<!--r2/gemini_test-->.
- **`r3` used made-up place names and more "quarter to" times.** On new patterns and places it reached
  92.5%<!--r3/test_new-->, but only 90.0%<!--r3/gemini_test--> on Gemini-written messages.

- **`r4` combined both fixes.** It got 100.0%<!--r4/test_same--> of familiar-looking messages and 99.0%<!--r4/gemini_test--> of
  Gemini-written ones right, but only 81.0%<!--r4/test_new--> of new patterns and places: lower than either fix
  alone. Lesson 4 suggests why.

Each fix helped most with the weakness it targeted, which is why they were tested one at a time.

## 4. Longer training can make new names worse

Two runs trained on about a quarter more examples than the others, and both did worse on new
patterns and places, mostly on the place names (places right: 85.0%<!--dense_c1/test_new/place--> and 81.0%<!--r4/test_new/place-->, against
92.5%<!--r2/test_new/place--> and 93.0%<!--r3/test_new/place--> in the shorter runs):

- `dense_c1` had the same data as `r2`, but 1,088<!--dense_c1/examples--> examples instead of 880<!--r2/examples-->: 83.5%<!--dense_c1/test_new--> instead of 89.0%<!--r2/test_new-->.
- `r4` had 1,096<!--r4/examples--> examples: 81.0%<!--r4/test_new-->, against 92.5%<!--r3/test_new--> for `r3` with 880<!--r3/examples-->. (`r4` also had the
  Gemini messages.)

A likely reason: the longer a model trains on the same 24 place names, the more it memorises them
instead of copying names from the message. But both longer runs also used a corrected
learning-rate schedule, so the steps and the schedule changed together. A run that changes only the
number of steps is needed to tell them apart.

## 5. When you change a model's shape, keep its answers at the start

The first looped design (`loop_v1`) dropped half the layers and ran the rest twice. Its loss started
at 20.3999<!--loop_v1/loss@1--> instead of 1.9316<!--dense_c1/loss@1-->, and after 7.2<!--loop_v1/minutes--> minutes it scored 0.0%<!--loop_v1/test_same--> on all three tests. The gated
looped design and the mixture-of-experts model both start with exactly the dense model's answers;
tests check that on a tiny model. See [model-kinds.md](model-kinds.md).

The mixture-of-experts model (`moe_c1`) did start well: in the same 9 minutes it saw only 560<!--moe_c1/examples-->
examples, and it got 89.0%<!--moe_c1/test_new--> of new patterns and places right, against 83.5%<!--dense_c1/test_new--> for dense. With half
the examples, this may be the effect of lesson 4 rather than of the experts.

## 6. Check the checks

Three of the checks written for this project were wrong at first:

- The checker for Gemini's messages dropped 31 good messages, because it did not accept forms like
  "4:00 pm" or "delivered". It now accepts them, and a test covers those cases.
- One test compared a value with itself, so it could never fail. It was replaced.
- A test for the looped model's cache passed even on deliberately broken code, because it compared the
  final words instead of the scores. It now compares the scores.

Every test added since then was also run on deliberately broken code, to show that it fails.

## 7. A short speed test is only a rough guide

A 6-step speed test said 3.39<!--speed_c1/dense/speed--> seconds per step for dense; the real run averaged 3.94<!--dense_c1/sec_per_step--> seconds. For the
first looped design it said 4.33<!--speed_c1/loop/speed--> seconds; the real run averaged 3.70<!--loop_v1/sec_per_step-->. So the dense run reached the
9-minute hard stop before finishing its planned steps. Leave room under the time limit.

## What these lessons cannot show

- They come from one model, one narrow task and one run per setting.
- Some choices (which data to use next, which models to publish) were made by looking at test
  scores, so the best scores are slightly too optimistic. A separate validation file would avoid
  that.
