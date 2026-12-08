# Lesson 9: Exercises

The best way to learn is to change one thing, **guess the result first**, then check. Write your guess down
before you run anything.

The commands assume you followed "Train it yourself" in the [README](../../README.md): the code is installed,
`python3 make_data.py data` has run, and you can train for a few minutes. Training times here are for an
8-core CPU; a laptop may be slower or faster. Each exercise names the file or class to look at.

## Warm-up: no training needed

1. **Tokens.** Which of these needs the most tokens: "Kestrel Way", "Castle Street", "📦"? Guess, then check
   with `tokenizer.encode(...)` ([lesson 3](03-tokens.md)).
2. **The checker.** Write three messages that the `MessageChecker` wrongly rejects, even though they say
   the right answer. Hint: other ways to write a time or a day. What would you add to
   `smalljson/support/gemini.py`, and what new test would prove your change?
3. **A planted mistake.** In `smalljson/parts/layers/functions.py`, find `rotary` and change
   `x.data * cos + swapped(x.data) * sin` to `x.data * cos - swapped(x.data) * sin`. Guess which tests will
   fail, then run `python3 -m pytest tests/test_model.py tests/test_engine.py`. Why does a gradient test fail
   too, although the gradient formula was not touched? Undo the change afterwards.
4. **Scores from saved answers.** Open `runs/r1/predictions_test_new.jsonl` and count by hand how many of
   the first 20 answers are fully right; times 5, that is a rough percentage. Then run
   `python3 evaluate.py --rescore runs/r1`, which scores all 200: how close was your sample?

## Training experiments

Each one changes one setting. Keep everything else the same, so the difference has one cause.

Runs 5 to 8 train for 60 steps, about 4 minutes on the 8-core server; `--minutes 9` only stops a slower
computer early. Runs 9 and 10 use `--schedule time`, so they train until the 9 minutes are up.

| # | Change | Command (add `--minutes 9`) | Guess first | Look at |
|---|---|---|---|---|
| 5 | half the learning rate | `train.py --data data --lr 1e-4 --out m_lr` | does the loss fall slower? | `run.json` losses |
| 6 | train only the top 6 of 30 layers (and the final norm) | `train.py --data data --train-layers 6 --out m_top6` | faster steps? fewer right? | seconds per step, scores |
| 7 | no Gemini messages vs with them | `train.py --data data --out m_a` and `train.py --data data --extra gemini/gemini_train.jsonl --out m_b` | which does better on `gemini_test`? | the three test scores |
| 8 | made-up place names | `make_data.py data_v2 --train-only --varied-places 0.5 --avoid data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl`, then `train.py --data data_v2 --out m_v2` | better on `test_new`? | the place field's score |
| 9 | the looped kind, repeating only layers 21 to 30 (the code counts from 0, so that is start 20) | `train.py --data data --arch loop --loop-start 20 --schedule time --out m_loop20` | faster than the default looped model? | seconds per step |
| 10 | 8 experts instead of 4 | `train.py --data data --arch moe --experts 8 --schedule time --out m_moe8` | more weights: better, or slower? | weights, scores |

After each run, test it:

```bash
python3 evaluate.py --model m_lr --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

## Bigger projects

11. **A validation file.** The lessons admit that choices were made by looking at test scores. Make a
    fourth file, `data/valid.jsonl`, for choosing settings, and keep the test files for the final score
    only. Where in `DatasetBuilder.make_files` would it go?
12. **Several seeds.** Lesson 8's learning-rate idea is "likely, not proven". Train `dense` three times with
    `--seed 1`, `--seed 2` and `--seed 3`. How much do the scores move between seeds? Is the gap between
    the kinds bigger than that?
13. **A new field.** Add a `colour` field (for example "red boxes"). What has to change: `parts/data/task.py`, the
    phrasebook, the message writer, the checker, the scorer? Which tests would you write first?

Next, for the Java version: [Lesson 10, object-oriented programming again](10-oop-in-java.md) · Back to the
start: [Lesson 1](01-the-job.md) · Words you may not know: [glossary](../glossary.md) · Where
everything is in the code: [code tour](../code-tour.md)
