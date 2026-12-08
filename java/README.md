# small-llm-json-cpu, Java version

The same project as the Python version in the folder above, written in Java 17 with no libraries. The data
maker, the Gemini checker, the tokenizer, the weight files, the engine that finds gradients, the three kinds of
model, training and testing are all written by hand. JUnit is used only by the tests.

Each Python script is a job of one Java command, with the same options and the same defaults. The Java version
reads and writes the same files as the Python version: the data, the model folders, the run records, the
results tables.

## Start here: two pages

Two files show every key idea of a language model, as real code that runs. Read them first: every other class is a
detail of one of their steps. The Python version has the same two pages (`smalljson/core/model.py` and
`training.py`) and the same layout below them.

- [`Model.java`](llm/src/main/java/smalljson/core/Model.java): how the model **computes**. Token numbers go in; each
  token becomes 576 numbers; 30 layers change them (attention, then feed-forward); the output layer gives a score to
  every token that could come next. Writing an answer is the same run again and again, one new token each time.
- [`Training.java`](llm/src/main/java/smalljson/core/Training.java): how the model **learns**. The training loop, one
  step, the loss, how an example becomes tokens; then testing: answers and scoring.

| On the model page | What it does | The details, one level down |
|---|---|---|
| `hiddenStates` | the embedding, then every layer in turn, then the final norm: 576 numbers for each token | `Embedding`, `RotaryEmbedding`, `Backbone.steps`, `RMSNorm` |
| `block` | one layer: attention, then feed-forward, each added to the running numbers | `Attention`, `FeedForward`, `Block` |
| `scores` | the output layer: a score for each of the 49,152 tokens that could come next | `Linear` (tied to the embedding table) |
| `write` | writing: take the best-scoring token, add it, run again; a cache keeps what was already read | `LeftPaddedBatch`, `KVCache` |

New to object-oriented programming, or rusty? [Lesson 10](../docs/learn/10-oop-in-java.md) goes through its ideas
(classes, private fields, interfaces, inheritance) on the classes of this code.

The rest of this section follows the training page.

The model starts from weights that were already trained on a lot of text, so it already writes fluent text.
Training here only has to teach it one answer format, and that takes minutes, even on a laptop.

**One example.** Training shows the model a message and the JSON answer it should write, as one text. Only the
last line, the answer, counts in the loss:

```text
<|im_start|>user
Turn this request into JSON: Hi! Please grab eleven parcels from Castle Street. Time: tmrw at quarter to 2 in the afternoon. ASAP please. Thank you.<|im_end|>
<|im_start|>assistant
{"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}<|im_end|>
```

The text is cut into tokens: pieces of words, of which the model knows 49,152. Each token becomes a number.

**How the loss reads a row.** At each place, the model guesses the next token (in `loss`: the guess at place t
is checked against token t + 1). Only the guesses of answer tokens are checked, so the first one is made at the
prompt's last place. Take a row of 5 tokens: 2 from the prompt, then 2 from the answer, then the end token:

| Place | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Token | prompt | prompt | answer | answer | end |
| The guess made here is checked against | skipped: the next token is still the prompt | answer 1 | answer 2 | end | nothing: no token comes next |

```mermaid
flowchart TD
    E["an example: a message and its JSON answer"] --> B["encode: the prompt's tokens, then the answer's"]
    B --> M["the model: a score for every possible next token"]
    M --> L["loss: how wrong the scores were, on the answer's tokens only"]
    L --> G["backward: a gradient for every trained weight"]
    G --> W["clip, then AdamW: every trained weight moves a little"]
    W -->|the next step, with new examples| E
    T["testing: a message as a prompt"] --> R["write: one token at a time"]
    R --> S["score: are all 7 fields exactly right?"]
```

| On the page | What it does | The details, one level down |
|---|---|---|
| `fineTune` | the training loop: step after step until the planned steps are done or the time is up; the learning rate rises over the first 5 steps (the default), then falls | `Batcher`, `Schedule`, `RunLog` |
| `step` | one step: forget the old gradients, measure the loss, find the gradients, clip them, move every weight being trained | `AdamW`, `math.Tensor` |
| `loss` | the model's output at place t is its guess for token t + 1; only the answer's tokens count | `Model.hiddenStates`, `Model.scores`, `ModelKind`, `Functions.crossEntropy` |
| `encode` | an example as a row of tokens: the prompt, then the answer; only the answer counts | `PromptFormat`, `ByteLevelBpeTokenizer`, `Batch.pad` |
| `answers` | testing: the model writes an answer for each prompt, a batch at a time | `Model.write`, `PromptFormat` |
| `score` | an answer counts only if all 7 fields are exactly right | `StrictScorer` |

**The words on the page.**

- A *weight* is one of the model's numbers: 134.5 million in the dense kind (the model as it was pretrained), 15
  more in the looped kind, and 254 million in the MoE kind.
- A *tensor* is a block of numbers with a shape. For example, (8, 90, 576) is 8 rows (examples) of 90 places
  (tokens), and each place holds 576 numbers. A tensor also remembers how it was made, which `backward()` uses.
- *Inside the model*, each token becomes a list of 576 numbers (its row in a table learned in pretraining). Then
  30 layers change those numbers, one layer after the other. In each layer, attention lets each token take in what
  the earlier tokens hold (so the answer's quantity can draw on "eleven" in the message), and the feed-forward part
  works on each token alone. At the end, the output layer turns a token's 576 numbers into 49,152 scores, one for
  each token that could come next. The page computes these scores only where it needs them: in training, at each
  place whose next token belongs to the answer; when writing, at the last place.
- The *loss* says how wrong the guesses were. The 49,152 scores become chances that add up to 1 (softmax: a bigger
  score gets a much bigger chance). For one token, the loss is minus the natural log (ln) of the chance given to the
  right token: about 0.01 when that chance is 0.99, and 4.6 when it is 0.01. Lower is better, and 0 would be
  perfect. This loss is called cross-entropy. The loss a step reports is its average over all the answer tokens in
  the batch; for MoE, the step also lowers a second, small loss (see below).
- A *gradient* says, for one weight, which way the loss goes up, and how steeply. Each step moves the weight a
  little the other way. `backward()` goes back through the steps that made the loss and finds the gradients of all
  the weights being trained ([lesson 5](../docs/learn/05-training.md) shows how).
- *Clipping*: take all the gradients as one long list of numbers and measure its size (the square root of the sum
  of the squares). If the size is above 1, every gradient is shrunk by the same factor, so one odd batch cannot
  throw training off.
- *AdamW* then moves every weight that is being trained: all of them, unless `--train-layers` picks only the top
  layers. Each weight gets a step size of its own, based on its recent gradients.
- The *learning rate* sets how big the steps are. It rises over the first steps, so the steps stay small while
  AdamW has seen only a few gradients; then it falls, so the last steps make only small changes. With
  `--schedule time`, the fall follows the clock instead of the step count. Either way, the loop stops before a step
  that would end past the time limit (`--minutes`), judging by how long the last step took.
- *Padding*: all rows of a batch must be the same length (a tensor is a rectangular block), so short rows are
  filled up. A token looks only at itself and the tokens before it. In training, the padding goes at the end of a
  row, where no real token looks at it; the loss skips it, and MoE's balance loss is told which tokens are real. In
  testing, it goes at the start, so the last token of every prompt lines up in the last column, where the next
  token is read. There the padding sits before real tokens, which do look back, so a mask tells attention to skip
  those places.
- *Writing* (testing): at each step the model takes the token with the highest score (no randomness), so the same
  prompt always gives the same answer. It stops at the end token, or after 72 tokens.
- A *cache* keeps what the model worked out for the tokens it has already read, so each new token costs one short
  pass instead of reading everything again.
- *MoE* (mixture of experts) is one of the three kinds. In every second layer, the feed-forward part becomes 4
  copies, the experts, and a small router sends each token to 2 of them. In training, MoE adds a second, small
  loss, the *balance loss*, which keeps the router from sending every token to the same expert. That loss is made
  only in training mode, so `fineTune` always switches the model back to test mode at the end, even after an error.
- A *kind* (dense, looped or MoE) changes the model once, when it is built, so testing needs no kind. Training
  still goes through the kind, so that MoE can add its balance loss.

Both pages are real code that runs: the train, evaluate and try jobs call them, and the tests check them against
PyTorch's and Hugging Face's numbers.

## The levels

The code reads from the top down: the two pages, then the parts they connect, then the jobs and files around them.

| Level | Where | What | May use |
|---|---|---|---|
| 1. core | `smalljson.core` | the two pages: `Model` and `Training` | parts, foundations |
| 2. parts | `smalljson.parts.*` | the pieces the pages connect, one file per idea; they hold the weights and compute, and never read or write files | other parts (one way: see below), foundations |
| 3. support | `smalljson.support.*` | the jobs, the files, making the practice data, the results tables | everything |
| foundations | the Maven modules [`math`](math/) and [`text`](text/) | numbers, tensors and gradients; JSON and strings, as Python writes them | nothing |

Two checks keep the levels honest. The build: a module sees only the modules it lists, so math code cannot use
the language model. And `LevelsTest`: the core and the parts never use support or files; the parts never use the
core; and inside the parts, the kinds may use the model, the model may use the layers, and all of them may use the
small value classes, never the other way round.

**The parts**, from the example to the score (after the pages, read them in this order):

| Package | What it holds |
|---|---|
| `parts.data` | the task (7 fields), one example (a message and its answer), the prompt text |
| `parts.tokenizer` | text to token numbers and back: SmolLM2's byte-level BPE |
| `parts.training` | batches (which examples go together, and padding), the learning-rate schedule, AdamW, the settings, the run log |
| `parts.model` | the transformer, one file per idea: `Attention`, `FeedForward`, `RMSNorm`, `RotaryEmbedding`, `Block` (one layer), `Backbone` (embeddings, 30 blocks, a final norm), `LanguageModel` (with the output layer), `KVCache`, `LeftPaddedBatch` |
| `parts.layers` | weight tables and the model operations (linear, attention, softmax, ...), each with its gradient |
| `parts.values` | small classes in place of loose arrays, each checked once when it is made: `TokenIds` and `Positions` (both a kind of `IntGrid`), the attention masks `CausalMask` and `PaddedMask`, the rotary `Angles` |
| `parts.kinds` | the three kinds of model, one folder each: `dense` (the model as it was pretrained), `looped` (the top 15 layers run a second time; each second pass adds gate × its change to every token's numbers, where the gate is one learned number that starts at 0, so at first the looped model gives the same results as the dense one), `moe` (in every second layer, the feed-forward part becomes 4 copies, the experts, and a small router picks 2 of them for each token) |
| `parts.evaluation` | strict scoring of written answers |

**Support:**

| Package | What it holds |
|---|---|
| `support.cli` | the jobs, one per Python script (table below), and the command-line options |
| `support.storage` | everything on disk: model folders, the safetensors weight format, the base-model download, `.jsonl` files |
| `support.practicedata` | making the practice data by code |
| `support.gemini` | the Gemini prompts, and the checker for Gemini-written messages |
| `support.results` | the README's results tables and charts, rebuilt from `runs/` |

## Build, test, run

You need Java 17 and Maven.

```bash
mvn -q -f java/pom.xml test                          # all Java tests (the math twice: vector and plain loops)
mvn -q -f java/pom.xml package -DskipTests           # builds java/target/smalljson.jar
java/smalljson.sh --help                             # the jobs
```

`java/smalljson.sh` starts Java with the two settings it is fastest with (see [Speed](#speed)). Training every
weight needs more memory than Java takes by default: give it 8 GB or more (`JAVA_OPTS=-Xmx8g`), and 12 GB or more
for the MoE kind.

| Java job | Python script | What it does |
|---|---|---|
| `make-data` | `make_data.py` | write the practice data (the same bytes) |
| `gemini-data prompts` / `check` | `gemini_data.py` | write the Gemini prompts, or keep the Gemini replies that pass the checker |
| `train` | `train.py` | fine-tune a model (dense, loop or moe) within a time limit |
| `evaluate` | `evaluate.py` | test a model, or score saved answers again (`--rescore`) |
| `try` | `try_model.py` | try a model on your own messages |
| `export` | `export_model.py` | pack a model for a release, with 16-bit weights |
| `make-results` | `make_results.py` | rebuild the results tables and charts from `runs/` (`--check` to compare) |

To try it quickly: `java/smalljson.sh make-data` writes the practice data into `data/` (the Gemini-written files
are already in `gemini/`); the base model, about 270 MB, downloads on first use into `~/.cache/smalljson`; and a
speed test of 2 steps checks the setup: `JAVA_OPTS=-Xmx8g java/smalljson.sh train --data data --speedtest 2`.

For example, one run of comparison 3:

```bash
JAVA_OPTS=-Xmx12g java/smalljson.sh train --data data --extra gemini/gemini_train.jsonl --arch moe --schedule time \
    --minutes 8.5 --steps 10000 --out model_moe
java/smalljson.sh evaluate --model model_moe --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

A run made by the Java version says `"implementation": "java"` in its `run.json`.

## How it was checked

The Java version is checked against what the Python version made, not against itself. Small Python scripts in
[`tests/fixtures/recorders/`](../tests/fixtures/recorders/) (the ones named `record_java_*`) recorded the Python
version's results into [`tests/fixtures/java/`](../tests/fixtures/java/); the Java tests compare with those files,
and with the files the Python tests already used (Hugging Face's and PyTorch's own numbers).

| Part | Python | Java | Checked against |
|---|---|---|---|
| Python's random numbers | `random.Random` | `math.random.PythonRandom` | numbers recorded from Python, 6 seeds |
| Python's JSON text | `json.dumps`, float `repr` | `text.Json`, `text.PythonFloat` | texts recorded from Python, 900+ floats |
| The answer, the prompt | `parts/data/` | `parts.data` | the exact prompt and answer text |
| The practice data | `support/data.py`, `phrasing.py` | `support.practicedata` | all 4 shipped data files: the same bytes (SHA-256) |
| Gemini prompts and the checker | `support/gemini.py` | `support.gemini` | the prompts that were sent (SHA-256); the Python checker's exact verdict on 4,268 messages |
| The tokenizer | `parts/tokenizer/` | `parts.tokenizer` | Hugging Face's token numbers (132 tricky texts, 200 prompts, 4,000 messages); 400 texts with characters of every Unicode group; broken UTF-8 |
| Weight files, 16-bit numbers, the download | `support/weights.py`, `hub.py`, `math/bfloat16.py` | `support.storage`, `math.numbers` | a file with every number type written by Python: Java reads it and writes the same bytes; PyTorch's 16-bit rounding |
| The engine | `math/`, `parts/layers/`, `parts/training/adamw.py` | `math`, `parts.layers`, `parts.training` | each of 27 operations gives the Python engine's output and gradients; AdamW gives exactly the same bits |
| The model and its three kinds | `core/model.py`, `parts/model/`, `parts/kinds/` | `core.Model`, `parts.model`, `parts.kinds` | Hugging Face's scores (within 0.0001) and greedy answer on a tiny model; cache, padding, loop and MoE starts, saving and loading |
| Training and testing | `core/training.py`, `parts/training/`, `parts/evaluation/` | `core.Training`, `parts.training`, `parts.evaluation` | PyTorch's losses, gradients and weights after 2 steps, for all three kinds (from PyTorch's own start values for the gates and routers); Python's batches; every saved run in `runs/` scored again |
| The jobs, the results tables | the scripts, `support/results.py` | `support.cli`, `support.results` | the scripts' tests, end to end; the README and lesson tables rebuilt character for character |

Each Java test was also shown to fail on a planted mistake (a wrong sign, a missing word in a list, a changed
rounding rule). Where a test missed one, a new test was added until it was caught.

Some differences between Python and Java needed care:

- **Regular expressions.** In Python, `\w`, `\s` and `\d` match letters, spaces and digits of any language (and
  `\b`, the edge of a word, uses the same idea of a letter); in Java, by default, only the plain English ones.
  `text.PyRegex` writes them out as explicit lists, so the checker's patterns mean the same in both.
- **Characters.** Java keeps an emoji (and some rare letters) as two halves; Python as one character. The
  tokenizer works on whole characters, as Python does.
- **Broken text.** For the bytes `ED A0 80` (not valid UTF-8), Python writes three "�" and Java's own decoder one;
  the tokenizer's decoder follows Python's rule.
- **Rounding a printed number.** Python rounds a tie to the even digit (0.125 shows as 0.12); Java's
  `String.format` rounds it up. `text.PythonFormat` follows Python, so the results tables come out the same.

## Speed

Almost all of a training step is matrix multiplication. Python leaves it to NumPy's math library; here it is a
loop written by hand, in two versions. Both do the same job behind one interface (`math.MatrixProduct`), and
`Matrix.times` uses the one that fits how Java was started:

- **Vector loops** (`math.VectorMatMul`), with the JDK's vector API: each step works on 4 numbers at once and
  keeps a 4 x 16 block of the result in the CPU's registers. The vector API is an "incubator" part of Java 17, so
  Java must be started with `--add-modules jdk.incubator.vector`. `java/smalljson.sh` does that.
- **Plain loops** (`math.MatMul`), used when that setting is missing: 16 s a step on the M1 Pro, against 3.8 s for
  the fastest vector setup (the table below).

Both add up every number in the same order whatever the number of threads, so a result never depends on it.

One training step of the real model (8 examples, about 740 tokens), measured step by step:

| | Apple M1 Pro, 8 threads | desk server, 8 ARM cores |
|---|---|---|
| plain loops, Java's default garbage collector | 16 s | |
| vector loops, default garbage collector | 4.4 to 7.6 s (slower each step) | |
| vector loops, the "parallel" garbage collector (`-XX:+UseParallelGC`) | 4.4 to 5.0 s | |
| ... and the other loops (norms, SiLU, adding) on all threads too | 3.8 s | 8.05 s |
| ... and the threads wait for each other less (one round per multiply) | | 5.8 s |
| NumPy (Python version) | | 4.45 s |

The small classes of version 0.4.0 (`Matrix`, `Shape`, the masks and the rest) cost no speed. On the desk
server, the jar from before and the jar with them each ran 12 timed steps of every kind, in turn, two rounds
(median seconds per step, before then after): dense 7.11 then 5.60, and 6.44 then 5.59; looped 8.42 then 8.66, and
7.97 then 7.55; MoE 7.38 then 7.42, and 8.69 then 8.35. The differences between the two rounds are as large as the
differences between the jars.

These are times for one fixed step. The README's [Java section](../README.md#the-java-version) compares whole
8.5-minute runs instead: on average 6.13 s per step for Java and 5.46 s for NumPy.

- The default garbage collector (G1) treats every table over 2 MB as a special "huge" object, and most of this
  model's temporary tables are 2 to 5 MB; its pauses grew with every step. The parallel collector has no such case.
- On the desk, one thread of the vector loops does 20 to 22 billion operations a second (about half of what an
  ARM core can do); NumPy's math library (OpenBLAS) does about 280 billion on 8 cores, the Java loops 77 to 170.

## Results

On the training server (8 ARM cores, the one all runs used):

- The three v0.1.0 release models answered all 1,800 test messages in Java exactly as recorded.
- Comparison 3 again, with the Java version: the runs `dense_java`, `loop_java` and `moe_java` in
  [`runs/`](../runs/). Their scores are in the README's [results table](../README.md#results), and its
  [Java section](../README.md#the-java-version) compares them with the NumPy runs.

## What differs from the Python version

- **The MoE router's random start.** Only the MoE router starts from random numbers (everything else is the
  downloaded model). The Java version uses Java's own random number generator for it, so for the same seed the
  router starts with other numbers than NumPy's, as NumPy's differed from PyTorch's. The order of the training
  examples does use Python's generator (`math.random.PythonRandom`), so the batches are the same.
- **The last bits of the math.** The Java loops add numbers in another order than NumPy's library, and use fused
  multiply-adds. The results agree to about 6 digits, but a training run changes the weights hundreds of times,
  and lesson 8 shows that such tiny differences can move a run's test score by several points. So a Java run is
  a new sample of the same experiment, not a copy of a Python run.
- **Unicode versions.** Java 17 knows Unicode 13; Python 3.12 knows Unicode 15. A character added in between could
  be cut into tokens differently. None of the test texts has one.
- **Small classes in place of loose arrays.** Python passes NumPy arrays, which know their own shape. Java's plain
  arrays do not, so the Java version wraps them: `Matrix` and `Shape` in `math`, and `TokenIds`, `Positions`, the
  masks and `Angles` in `parts.values`. They change no result; [lesson 10](../docs/learn/10-oop-in-java.md) shows
  what they are for.
- **Not ported:** the engine's `@` operator (no model uses it) and the lessons' Python examples.

## Python and Java, side by side

Both versions have the same levels and the same ideas, so a file is easy to find in the other language:

| Python (`smalljson/`) | Java (`smalljson.`) |
|---|---|
| `core/model.py`, `core/training.py` | `core.Model`, `core.Training` |
| `parts/data/`, `parts/tokenizer/` | `parts.data`, `parts.tokenizer` (reading `tokenizer.json`: `support.storage.Checkpoint`) |
| `parts/layers/` (`functions.py`, `layers.py`, `init.py`) | `parts.layers` (random numbers: `math.random.SeededRandom`) |
| `parts/model/` (one file per idea) | `parts.model` (one class per idea) |
| `parts/kinds/dense/`, `looped/`, `moe/` | `parts.kinds.dense`, `parts.kinds.looped`, `parts.kinds.moe` |
| `parts/training/` (`adamw.py`, `batch.py`, `batcher.py`, `schedule.py`, `settings.py`, `run_log.py`) | `parts.training` (`AdamW` with its two loops, `PlainAdamW` and `VectorAdamW`; `Batch`, `Batcher`, `Schedule`, `TrainingSettings`, `RunLog`) |
| NumPy arrays of token numbers, positions, masks, angles | `parts.values` (`TokenIds`, `Positions`, `CausalMask`, `PaddedMask`, `Angles`) |
| `parts/evaluation/scorer.py` | `parts.evaluation.StrictScorer` |
| `math/tensor.py`, `math/bfloat16.py` | module `math`: `Tensor`, `Shape`, `Matrix` (with its two products, `MatMul` and `VectorMatMul`), `Broadcast`, `numbers.BFloat16` |
| `support/checkpoint.py`, `weights.py`, `hub.py` | `support.storage` |
| `support/data.py`, `phrasing.py` | `support.practicedata` (the `.jsonl` files: `support.storage.JsonlFile`) |
| `support/gemini.py`, `support/results.py` | `support.gemini`, `support.results` |
| `support/evaluating.py` | `support.cli.Evaluate` (test files) |
| the scripts | `support.cli`, one job each |
