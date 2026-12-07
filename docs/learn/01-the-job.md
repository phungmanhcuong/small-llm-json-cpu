# Lesson 1: The job

**You will learn:** what the model must do, why this job is good for learning, and what "fine-tuning" means.
**Code:** [`smalljson/parts/data/task.py`](../../smalljson/parts/data/task.py)

## One message in, one fixed answer out

A customer writes a short message to a courier company. The model must turn it into JSON with exactly
seven fields:

```text
Hi! Please grab eleven parcels from Castle Street. Time: tmrw at quarter to 2 in the afternoon. ASAP please.
```

```json
{"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}
```

| Field | Allowed values | What the model must do |
|---|---|---|
| `action` | pickup, delivery, return, cancel | map many verbs to one word: "grab", "collect" and "come and get" all mean pickup |
| `item` | box, envelope, parcel, bag, pallet | turn plurals into the singular: "parcels" means parcel |
| `quantity` | a number from 1 to 20 | read digits or words: "eleven" is 11, "a dozen" is 12 |
| `day` | Monday to Sunday, today, tomorrow | read short forms: "Fri", "tmrw" |
| `time` | "HH:MM" on the 24-hour clock | turn spoken times into clock times: "quarter to 2 in the afternoon" is 13:45 |
| `place` | the place name, copied exactly | copy a name, even one it has never seen |
| `urgent` | true or false | notice words such as "ASAP" or "right away" |

```mermaid
flowchart LR
    M["a message in everyday words"] --> L["the language model"] --> J["JSON with 7 fixed fields"]
    J --> S{"is every field right?"}
    S -->|yes| R["counts as right"]
    S -->|no| W["counts as wrong"]
```

## Why this job is good for learning

- **It can be checked.** Each answer is either exactly right or not, so the scores leave no room for
  opinion.
- **It needs a little understanding.** Copying words is not enough: the model must turn words into
  numbers and spoken times into clock times.
- **It is small.** A model with 135 million weights learns it in under 10 minutes on an 8-core CPU.

## Fine-tuning in one paragraph

The starting model, SmolLM2-135M-Instruct, was already trained by Hugging Face to read and write English.
It knows nothing about our seven fields. **Fine-tuning** shows it examples of messages with their right
answers, and after each small batch of examples it nudges the model's weights so that the right answers
become more likely. We do not teach it English; we teach it one job.

```mermaid
flowchart LR
    P["pretrained model:<br>reads and writes English"] -->|"fine-tuning:<br>about a thousand examples,<br>under 10 minutes"| F["fine-tuned model:<br>does this one job"]
```

## Try it

Start Python in the repo folder and type the lines after `>>>`. The lines without `>>>` are what Python
answers. Use the Python that has NumPy installed: after the README's quick start, that is `.venv/bin/python`.

```python
>>> from smalljson.parts.data.task import Answer
>>> answer = Answer("pickup", "parcel", 11, "tomorrow", "13:45", "Castle Street", True)
>>> answer.to_json()
'{"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}'
>>> answer.hour, answer.minute
(13, 45)
```

`to_json()` writes the fields in a fixed order, with no spaces. That exact text is what the model learns to
write.

Why fine-tune at all? Here is one test message, with the answer the untrained model wrote (even with
instructions and two worked examples in its prompt) and the answer after training. Both were saved in `runs/`:

```python
>>> from smalljson.support.data import JsonlFile
>>> before = JsonlFile("runs/before/predictions_test_same.jsonl").rows()[1]
>>> after = JsonlFile("runs/dense_c2/predictions_test_same.jsonl").rows()[1]
>>> print(before["message"])
Please drop off 17 pallets on Thursday at half past 4 in the afternoon to Fox Lane. Please do it as soon as possible. Thanks!
>>> print(before["output"])   # untrained
{"action":"drop off","item":"pallets","quantity":17,"day":"Thursday","time":"4:30","place":"Fox Lane","urgent":true}
>>> print(after["output"])    # after 8.5 minutes of training
{"action":"delivery","item":"pallet","quantity":17,"day":"Thursday","time":"16:30","place":"Fox Lane","urgent":true}
```

The untrained model already writes JSON, but in its own words: "drop off" is not one of the four actions,
"pallets" is not the item's name, and "4:30" is not a 24-hour time. After training, every field is right.

## Check yourself

1. A message says "drop off a dozen bags to Mill Lane on Fri at 5pm". Write its JSON.
   <details><summary>Answer</summary>

   `{"action":"delivery","item":"bag","quantity":12,"day":"Friday","time":"17:00","place":"Mill Lane","urgent":false}`
   </details>
2. The model wrote 14:45 where the right time is 13:45. Why does the whole answer count as wrong, and not
   as 6 of 7 right?
   <details><summary>Answer</summary>

   A courier who comes at the wrong time fails the job, so only a fully right answer counts. The test
   report still shows each field's own score, so you can see which field went wrong.
   </details>

Next: [Lesson 2, the data](02-the-data.md)
