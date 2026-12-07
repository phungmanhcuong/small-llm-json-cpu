# Messages written by Gemini

`gemini_train.jsonl` (400 rows) and `gemini_test.jsonl` (200 rows) hold delivery requests written by
Gemini (Neon, thinking level High) on 6 December 2026, each with its JSON answer. They add wording
that no code template would produce.

## How they were made

1. **Code picked every answer first**, at random, using the place names of the training data
   (`gemini_data.py prompts`).
2. **Gemini wrote one message per answer**, 100 answers per request, in its own style.
3. **Code checked every message** (`gemini_data.py check`, with the `MessageChecker` class in
   [`smalljson/support/gemini.py`](../smalljson/support/gemini.py)). The place, the number next to the item, the time,
   exactly one day, the action and the urgency must all be in the text. A message that fails any check is
   dropped.

## How well the check works

- **All 600 messages passed.**
- **The checker is not too loose.** Each message was also paired with another message's answer. The
  shuffle happened to give one message its own answer back, so there were 599 truly wrong pairs, and the
  checker rejected all 599. (Before version 0.2 this page said "all 600"; rebuilding the checker found the
  one pair that was not wrong.)
- **The first checker was too strict.** It dropped 31 good messages, because it did not accept forms
  like "4:00 pm" or "delivered". [`tests/test_gemini.py`](../tests/test_gemini.py) now covers those cases.

## Using them

- `train.py --extra gemini/gemini_train.jsonl` adds the 400 training messages.
- `gemini_test.jsonl` is the "Gemini-written" column of the results table.
- If you reuse these messages to train your own models, check Google's terms for Gemini output first.

How the rest of the data is made: [lesson 2, the data](../docs/learn/02-the-data.md).
