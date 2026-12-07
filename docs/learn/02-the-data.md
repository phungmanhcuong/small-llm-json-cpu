# Lesson 2: The data

**You will learn:** how to make training data whose answers are always right, why there are three test
files, and how to use another AI's writing safely.
**Code:** [`smalljson/support/data.py`](../../smalljson/support/data.py), [`smalljson/support/phrasing.py`](../../smalljson/support/phrasing.py),
[`smalljson/support/gemini.py`](../../smalljson/support/gemini.py)

## Answer first, then the message

Writing thousands of messages by hand and labelling each one would be slow and full of mistakes. So code
writes them, in an order that cannot go wrong:

```mermaid
flowchart LR
    A["1. pick a random answer<br>(AnswerSampler)"] --> B["2. write a message<br>that says it<br>(MessageWriter)"]
    B --> C{"3. was this message<br>written before?"}
    C -->|no| D["keep it"]
    C -->|yes| A
    D --> E["train.jsonl<br>test_same.jsonl<br>test_new.jsonl"]
```

1. **Pick an answer.** An action, an item, a number from 1 to 20, a day, a time between 08:00 and 19:45
   in 15-minute steps, a place, and urgent (30% of the time).
2. **Write a message that says it.** Fill one of 24 sentence patterns with words picked at random:
   several verbs for each action, numbers as digits or words, spoken times, and days as names, short
   forms, "today" or "tomorrow". Sometimes add a greeting, an urgency phrase or a thank-you, and
   sometimes write the whole message in lower case.
3. **Never repeat a message**, not even with other capital letters or without its full stop.

Because the answer comes first, every answer is right by construction. The same seed always gives the same
bytes: a test checks the SHA-256 fingerprint of every file.

**A known flaw.** For one envelope, the data maker writes "a envelope" instead of "an envelope" (15 of the
3,400 messages). It stays as it is, because changing the data would change every published score; the Gemini
checker accepts "an envelope".

## Three test files

| File | What it holds | What it shows |
|---|---|---|
| `test_same.jsonl` | new messages made from the training patterns and places | did the model learn the job on familiar-looking text? |
| `test_new.jsonl` | 8 sentence patterns and 6 place names that never appear in training | did it learn the job, or only memorise patterns and names? |
| `gemini_test.jsonl` | messages written by Gemini, in its own words, about the training places | how does it do on wording that no code template made? |

Each file has 200 messages, and no test message appears in the training data. The first message of each file
shows the difference:

```python
>>> from smalljson.support.data import DatasetBuilder, JsonlFile
>>> files = DatasetBuilder(20261206).make_files()   # the same files make_data.py writes into data/
>>> print(files["test_same"][0].message)
Could you take back thirteen envelopes to Bay Road at half past 7 in the evening on Monday?
>>> print(files["test_new"][0].message)
Good morning. Could somebody please cancel the pickup of 20 pallets at Pebble Wharf, ideally later today at 14:30? Thanks!
>>> print(JsonlFile("gemini/gemini_test.jsonl").examples()[0].message)
Hi, please deliver 11 boxes to Ash Grove on Saturday at 7:15 pm. Thanks.
```

The first sounds like the training messages. The second uses a sentence pattern ("Could somebody please ...")
and a place (Pebble Wharf) that training never shows. The third is Gemini's own wording.

## Messages from another AI, checked by code

Code-written messages all come from 32 fixed sentence patterns (24 for training and `test_same`, 8 only for
`test_new`), so they sound alike. For more natural wording, Gemini wrote 600 messages. But an AI can make mistakes, so Gemini never chose the answers:

```mermaid
flowchart LR
    A["code picks<br>600 answers"] --> P["prompt: one line<br>of facts per message"]
    P --> G["Gemini writes<br>the messages"]
    G --> C{"MessageChecker:<br>does the message<br>say every fact?"}
    C -->|yes| K["kept: 400 for training,<br>200 for testing"]
    C -->|no| X["dropped"]
```

The checker looks for each fact in the text: the place, the number just before the item, a time that
means the right time, exactly one day, a word for the right action, and urgency words only when the answer
is urgent. All 600 messages passed.

**Check the checker, too.** A checker that accepts everything would also "pass" every message. So each
message was also paired with another message's answer. The shuffle happened to give one message its own
answer back. The checker rejected all 599 truly wrong pairs, and kept that one, as it should.

## Try it

Pick an answer, then write a message for it:

```python
>>> import random
>>> from smalljson.support.data import TRAIN_PATTERNS, TRAIN_PLACES, AnswerSampler, MessageWriter
>>> rng = random.Random(7)
>>> answer, quarter_to = AnswerSampler(TRAIN_PLACES).sample(rng)   # quarter_to: say the time as "quarter to ..."?
>>> answer
Answer(action='return', item='envelope', quantity=13, day='Monday', time='09:00', place='Garden Court', urgent=False)
>>> MessageWriter(TRAIN_PATTERNS).write(rng, answer, quarter_to)
"Kindly take back 13 envelopes to Garden Court at 9 o'clock in the morning on Monday"
```

Check messages against that answer. An empty list means "says every fact":

```python
>>> from smalljson.support.gemini import MessageChecker
>>> checker = MessageChecker()
>>> checker.problems("pls send back 13 envelopes to Garden Court, Mon 9am", answer)
[]
>>> checker.problems("pls send back 13 envelopes to Garden Court, Tue 9am", answer)
['day']
>>> checker.problems("pls send back 13 envelopes to Garden Court, Mon 9am, ASAP", answer)
['urgent']
```

## Check yourself

1. Why is it safe to let code write the answers, but not Gemini?
   <details><summary>Answer</summary>

   Code picks the answer first and writes the message from it, so they cannot disagree. Gemini only
   writes words, and every message it wrote is checked against an answer that code picked.
   </details>
2. The first trained model (run `r1`) got 96.5%<!--r1/test_same--> of `test_same` right, but only 75.5%<!--r1/test_new-->
   of `test_new`. What does that tell you?
   <details><summary>Answer</summary>

   It does well on text that looks like its training data, but much worse on new wording and new place
   names: it memorised some patterns or names instead of learning the job in general.
   </details>

Next: [Lesson 3, tokens](03-tokens.md)
