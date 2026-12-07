# Lesson 6: Testing

**You will learn:** how a model's answers are produced and scored, why the rule is strict, and how anyone can
check the published scores.
**Code:** `answers` and `score` on the training page, [`smalljson/core/training.py`](../../smalljson/core/training.py);
`write` on the model page, [`smalljson/core/model.py`](../../smalljson/core/model.py); the strict rule in
[`smalljson/parts/evaluation/scorer.py`](../../smalljson/parts/evaluation/scorer.py)

## From test message to score

```mermaid
flowchart LR
    T["test message"] --> P["prompt"]
    P --> G["the model writes token by token,<br>always the highest score,<br>until the end token or 72 tokens"]
    G --> J["the text before the end token"]
    J --> C{"StrictScorer:<br>one JSON object,<br>7 fields, each right<br>in value and type?"}
    C -->|yes| R["right"]
    C -->|no| W["wrong"]
```

## The strict rule

An answer counts as right only if it is exactly one JSON object, with no other words around it, and every
field has the right value **and** the right type. In Python `1 == True`, but `1` is not a right answer for
`true`. The report also gives each field's own score and how often the output was valid JSON at all.

## Many messages at once

The evaluator gives the model 32 messages at a time, which is much faster on a CPU than one by one. The
messages have different lengths, so the short ones get padding **on the left**. Then every message ends at
the same place, and the next token of every row is written at the same position:

| Row | | | | | | next token |
|---|---|---|---|---|---|---|
| short message | pad | pad | Turn | this | ... | here |
| long message | Turn | this | request | into | ... | here |

A mask stops real tokens from looking at the padding. The positions count only real tokens, starting at 0
on the first real token: in the short row above, "Turn" sits in the third column but gets position 0. That matters because of the rotary positions ([lesson 4](04-the-model.md)): each
token is turned by an angle set by its position, so counting the padding would turn every token by the wrong
angle and change the answer. A test checks that a batch with padding writes exactly what each message writes
alone.

After the first step, the batch grows by one column per step, and only the new column goes through the
model. The keys and values of everything before it come from the cache ([lesson 4](04-the-model.md)):

```mermaid
flowchart TB
    S1["step 1: every row, all its prompt tokens<br>(the mask hides the left padding)"] --> C["cache: keys and values<br>of every prompt token"]
    S1 --> N1["each row's best next token:<br>a new column on the right"]
    N1 --> S2["next step: only the newest token of each row"]
    C --> S2
    S2 --> C2["the cache gets one more column"]
    S2 --> N2["each row's next token"]
    N2 -->|"until every row has written its end token, or 72 tokens"| S2
```

## The untrained model gets help

The untrained model has never seen our short prompt, so a fair "before" score needs help. With `--before`,
its prompt also holds instructions that list the seven fields, and two worked examples. Even so, it got only
1.0%<!--before/test_same-->, 3.5%<!--before/test_new--> and 2.0%<!--before/gemini_test--> of the three
test files right.

## Reading the mistakes

Every answer (the text the model wrote before its end token) is saved in `predictions_*.jsonl`, next to the
right answer. Since version 0.2, each saved answer also says if the model `finished`: true if it wrote its
end token, false if it ran out of room first. Reading the mistakes teaches more than the score. Here is one
from the first trained model (`r1`) on new wording:

```python
>>> from smalljson.support.data import JsonlFile
>>> row = JsonlFile("runs/r1/predictions_test_new.jsonl").rows()[40]
>>> row["message"]
'Good morning. Plan for this Monday at quarter to 5 in the evening: drop off nine envelopes to Pebble Wharf. No rush. Thank you.'
>>> row["answer"]["time"]
'16:45'
>>> row["output"]
'{"action":"delivery","item":"envelope","quantity":9,"day":"Monday","time":"12:45","place":"Pebble Wharf","urgent":false}'
```

"Quarter to 5" means 16:45, but the model wrote 12:45. "Quarter to" times were rare in the first training
data, and the fix was more of them ([lesson 8](08-experiments.md)).

## Check any score yourself

The scores depend only on the saved answers and the test files. To score the saved answers again, with no
model:

```bash
python3 evaluate.py --rescore runs/r2       # prints the exact-match score of each test file
python3 make_results.py --check             # checks that the README table matches runs/
```

## Try it

```python
>>> from smalljson.parts.evaluation import StrictScorer
>>> right = {"action": "pickup", "item": "box", "quantity": 3, "day": "Monday", "time": "17:30",
...          "place": "Mill Lane", "urgent": True}
>>> scorer = StrictScorer()
>>> scorer.score([right], ['{"action":"pickup","item":"box","quantity":3,"day":"Monday","time":"17:30","place":"Mill Lane","urgent":true}'])["exact"]
1.0
>>> scorer.score([right], ['{"action":"pickup","item":"box","quantity":3,"day":"Monday","time":"17:30","place":"Mill Lane","urgent":1}'])["exact"]
0.0
>>> scorer.parse('Sure! {"action":"pickup"}') is None   # extra words: not valid
True
```

## Check yourself

1. Why does the evaluator pad short messages on the left, while training pads them on the right?
   <details><summary>Answer</summary>

   When writing, every row's next token must come right after its own text, at the same position, so the
   text must end at the right edge. In training, the whole text is known, and padding after it is never
   seen by a real token, because a token only looks back. (The mixture of experts also keeps the padding
   away from its experts: [lesson 7](07-model-kinds.md).)
   </details>
2. Why save every answer, not just the score?
   <details><summary>Answer</summary>

   So that anyone can check the score, and so that the mistakes can be read: they show what to fix.
   </details>

Next: [Lesson 7, three kinds of model](07-model-kinds.md)
