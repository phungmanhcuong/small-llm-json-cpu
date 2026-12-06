# Messages written by Gemini

`gemini_train.jsonl` (400 rows) and `gemini_test.jsonl` (200 rows) hold delivery requests written by
Gemini (Neon, thinking High) on 6 December 2026, each with its JSON answer.

How they were made (`gemini_data.py`):

1. Code picked every answer first, at random, with the place names of the training data.
2. Gemini got the answers, 100 per request, and wrote one message per answer in its own style.
3. Code checked every message: the place, the number next to the item, the time, the one day, the
   action and the urgency must all be in the text. A message that fails is dropped.

All 600 messages passed. To be sure the checker is not too loose, each message was also paired with
another message's answer: the checker rejected all 600 of those wrong pairs.

The first version of the checker dropped 31 good messages (it did not accept "4:00 pm" or
"delivered", for example); `test_gemini_data.py` now covers those cases.
