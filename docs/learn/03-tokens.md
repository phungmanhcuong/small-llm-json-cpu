# Lesson 3: Tokens

**You will learn:** how text becomes numbers, why a space belongs to the word after it, and how the model can
copy a name it has never seen.
**Code:** [`smalljson/parts/tokenizer/tokenizer.py`](../../smalljson/parts/tokenizer/tokenizer.py)

A model works only with numbers. A **tokenizer** cuts text into small parts called **tokens** and gives each
one a number. SmolLM2 knows 49,152 different tokens: common words such as " boxes", parts of rarer words,
single letters, and even single bytes. So any text at all can be written with them.

## Four steps from text to numbers

```mermaid
flowchart TB
    T["Please pick up 12 boxes"] --> S1["1. cut out special tokens<br>(there are none here)"]
    S1 --> S2["2. cut into pieces<br>Please | ␣pick | ␣up | ␣ | 1 | 2 | ␣boxes"]
    S2 --> S3["3. write each piece as bytes,<br>and each byte as one visible character<br>(a space becomes Ġ)"]
    S3 --> S4["4. BPE: join neighbours,<br>following the merge list"]
    S4 --> N["10180, 4491, 614, 216, 33, 34, 10155"]
```

(␣ marks a space.)

### Step 2: pieces

The cutting rules come from GPT-2, and SmolLM2 uses them too. Text is cut wherever letters, digits,
punctuation and spaces meet. A word keeps the one space in front of it, so " boxes", with its space, is
one piece. Digits are different: SmolLM2 first cuts every digit apart, even from the space in front of it. So
" 12" becomes three pieces: " ", "1" and "2". That is the lonely ␣ in the diagram. Why cut digits apart? Then
every number is written with the same ten digit tokens, and the tokenizer never needs a token of its own for
12, 123 or 2026.

### Step 3: bytes as characters

Each piece is turned into bytes (UTF-8), and each byte is written as one visible character. Why not keep the
bytes as they are? Some bytes are invisible (the space, the newline, control codes), and the merge list of
step 4 is stored as text, so every byte needs a character that can be printed. So each of the 256 possible
byte values gets its own visible character. Bytes that are already visible letters, digits or signs stay
themselves; the space byte is shown as `Ġ` and the newline byte
as `Ċ`. An "é" is not one byte but two in UTF-8 (195 and 169), and each byte gets its own character
(`Ã` and `©`):

```python
>>> from smalljson.parts.tokenizer.tokenizer import ByteAlphabet
>>> list("é".encode())   # "é" is two bytes in UTF-8
[195, 169]
>>> ByteAlphabet().to_chars("é".encode()), ByteAlphabet().to_chars(" \n".encode())
('Ã©', 'ĠĊ')
```

That is why any text can be written with these characters, even emoji. One catch: the alphabet has all 256
characters, but SmolLM2's vocabulary leaves 21 of them out. They are 6 rare control bytes (such as byte 4,
written 0x04 in hexadecimal) and 15 byte values that ordinary text never uses. If such a byte ever shows
up, Hugging Face's tokenizer simply drops it, and so does ours.

### Step 4: BPE merges

BPE stands for "byte pair encoding". It starts with one character per byte. Then it looks up every pair of
neighbours in a list of 48,900 merges. The pair that comes first on the list is joined, everywhere it
appears, and this repeats until no pair is on the list. Here is " parcels":

| Merge | Parts |
|---|---|
| start | `Ġ` `p` `a` `r` `c` `e` `l` `s` |
| 1 | `Ġp` `a` `r` `c` `e` `l` `s` |
| 2 | `Ġp` `ar` `c` `e` `l` `s` |
| 3 | `Ġp` `ar` `c` `el` `s` |
| 4 | `Ġp` `ar` `c` `els` |
| 5 | `Ġpar` `c` `els` |
| 6 | `Ġpar` `cels` |
| 7 | `Ġparcels` |

" parcels" is a common English word, so it ends as one token. A rare name stays in parts: " Kestrel" ends
as `ĠK`, `est`, `rel`. This is how the model can copy a place name it never saw in training: it copies the
parts.

Where does the merge list come from? It was made before we got the model, from a large amount of text:
the pairs that appeared most often were added first.

## Special tokens

17 tokens are special. Two of them mark the turns of a chat, and they are in every training example:

- `<|im_start|>` (token 1) starts a turn.
- `<|im_end|>` (token 2) ends a turn. When the model writes it, its answer is finished.

Here is one whole training example, exactly as the tokenizer gets it. The model reads everything up to and
including the line `<|im_start|>assistant`; the last line is what it learns to write:

```python
>>> from smalljson.parts.data.prompt import PromptFormat
>>> from smalljson.parts.data.task import Answer
>>> chat = PromptFormat()
>>> answer = Answer("pickup", "box", 3, "tomorrow", "17:00", "North Gate", False)
>>> print(chat.prompt("Pick up 3 boxes from North Gate tomorrow at 5 pm") + chat.target(answer))
<|im_start|>user
Turn this request into JSON: Pick up 3 boxes from North Gate tomorrow at 5 pm<|im_end|>
<|im_start|>assistant
{"action":"pickup","item":"box","quantity":3,"day":"tomorrow","time":"17:00","place":"North Gate","urgent":false}<|im_end|>
```

To the model, all of it is one flat list of numbers. Here is the start of the answer turn, token by token:

```python
>>> from smalljson.support.checkpoint import read_tokenizer
>>> tokenizer = read_tokenizer("tests/fixtures/smollm2_tokenizer.json")
>>> ids = tokenizer.encode('<|im_start|>assistant\n{"action":"pickup","quantity":11}<|im_end|>')
>>> ids
[1, 520, 9531, 198, 39428, 4667, 25535, 18188, 1110, 14460, 38845, 1799, 33, 33, 109, 2]
>>> [tokenizer.decode([number]) for number in ids]
['<|im_start|>', 'ass', 'istant', '\n', '{"', 'action', '":"', 'pick', 'up', '","', 'quantity', '":', '1', '1', '}', '<|im_end|>']
```

Each special token is one number (1 and 2). The JSON signs are joined into tokens of their own, such as
`{"` and `":"`. And 11 is two tokens, "1" and "1", because every digit is cut apart.

Why special tokens, and not plain words like "User:"? A special token is one token that never appears in
normal text, so the model cannot mix it up with a customer's words, and the end token gives the model a
clear way to say "done".

The same text is used in two ways:

```mermaid
flowchart LR
    subgraph training ["training: the whole example is given"]
        P1["prompt<br>(not scored: nothing<br>to learn here)"] --> A1["answer + end token<br>(scored: the model<br>learns to write it)"]
    end
    subgraph answering ["answering: only the prompt is given"]
        P2["prompt"] --> A2["the model writes the answer,<br>one token at a time,<br>until it writes the end token"]
    end
```

Here "scored" means that training checks the model's guesses there and learns from its mistakes
([lesson 5](05-training.md) shows how). It is not the test score.

## A real-world surprise

The tokenizer file says "cut every digit apart" (step 2). While writing this project's own tokenizer, we
found that the `transformers` library (version 5) skips that step. On this project's 4,000 messages, both
ways give the same tokens, and a test checks that. But on some text they differ: for example, Arabic text
with a space before an Arabic digit. The lesson: when you rebuild something, compare it with the original on
many inputs, including strange ones. Our tests compare 132 tricky texts, and a separate run compared 20,000
random messy texts ([`tests/fixtures/README.md`](../../tests/fixtures/README.md)).

## Try it

```python
>>> from smalljson.parts.tokenizer.tokenizer import PieceSplitter
>>> PieceSplitter().split("Please pick up 12 boxes")
['Please', ' pick', ' up', ' ', '1', '2', ' boxes']
>>> tokenizer = read_tokenizer("tests/fixtures/smollm2_tokenizer.json")
>>> tokenizer.encode("Please pick up 12 boxes")
[10180, 4491, 614, 216, 33, 34, 10155]
>>> tokenizer.decode([10180, 4491, 614])
'Please pick up'
>>> tokenizer.merge_steps(" Kestrel")[-1]
['ĠK', 'est', 'rel']
>>> tokenizer.encode("<|im_end|>")
[2]
>>> tokenizer.alphabet.to_chars("é".encode("utf-8"))   # one letter, two bytes, two characters
'Ã©'
```

## Check yourself

1. How many tokens does "Please pick up 12 boxes" have, and why is "12" not one token?
   <details><summary>Answer</summary>

   7 tokens. SmolLM2's tokenizer cuts every digit apart, so "12" is "1" and "2".
   </details>
2. The model never saw "Kestrel Way" in training. How can it still write that name?
   <details><summary>Answer</summary>

   The tokenizer writes it as smaller parts it knows (`ĠK`, `est`, `rel`, ...). The model only has to copy
   those tokens from the message into its answer.
   </details>

Next: [Lesson 4, inside the model](04-the-model.md)
