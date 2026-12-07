# small-llm-json-cpu, Java version

The same project as the Python version in the folder above, written in Java 17 with no libraries. The data
maker, the Gemini checker, the tokenizer, the weight files, the engine that finds gradients, the three kinds of
model, training and testing are all written by hand. JUnit is used only by the tests.

Each Python script is a job of one Java command, with the same options and the same defaults. The Java version
reads and writes the same files as the Python version: the data, the model folders, the run records, the
results tables.

## Start here: the core on one page

[`Core.java`](llm/src/main/java/smalljson/core/Core.java) shows how the model learns, in one file. Read it first:
every other class is a detail of one of its steps.

**One example.** Training shows the model a message and the JSON answer it should write, as one text. Only the
last line, the answer, counts in the loss:

```text
<|im_start|>user
Turn this request into JSON: Hi! Please grab eleven parcels from Castle Street. Time: tmrw at quarter to 2 in the afternoon. ASAP please. Thank you.<|im_end|>
<|im_start|>assistant
{"action":"pickup","item":"parcel","quantity":11,"day":"tomorrow","time":"13:45","place":"Castle Street","urgent":true}<|im_end|>
```

The text is cut into tokens: pieces of words, of which the model knows 49,152. Each token becomes a number.

**How the loss reads a row.** At each place, the model guesses the next token. Take a row of 5 tokens: 2 from the
prompt, then 2 from the answer, then the end token:

| Place | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Token | prompt | prompt | answer | answer | end |
| The guess made here is checked against | skipped: the next token is still the prompt | answer 1 | answer 2 | end | nothing: no token comes next |

```mermaid
flowchart TD
    E["an example: a message and its JSON answer"] --> B["encode: the prompt's tokens, then the answer's"]
    B --> M["the model: a score for every possible next token"]
    M --> L["loss: how wrong the scores were, on the answer's tokens only"]
    L --> G["backward: a gradient for every weight"]
    G --> W["clip, then AdamW: every weight moves a little"]
    W -->|the next step| B
    T["testing: a message as a prompt"] --> R["write: one token at a time"]
    R --> S["score: are all 7 fields exactly right?"]
```

| On the page | What it does | The details, one level down |
|---|---|---|
| `fineTune` | the training loop: step after step until the planned steps are done or the time is up; the learning rate rises over the first 5 steps (the default), then falls | `Batcher`, `Schedule`, `RunLog` |
| `step` | one step: forget the old gradients, measure the loss, find the gradients, clip them, move every weight | `AdamW`, `math.Tensor` |
| `loss` | the model's output at place t is its guess for token t + 1; only the answer's tokens count | `LanguageModel`, `ModelKind`, `Functions.crossEntropy` |
| `encode` | an example as a row of tokens: the prompt, then the answer; only the answer counts | `PromptFormat`, `ByteLevelBpeTokenizer`, `Batch.pad` |
| `answers`, `write` | testing: the model writes each answer one token at a time, keeping a cache of what it has read | `LeftPaddedBatch`, `KVCache` |
| `score` | an answer counts only if all 7 fields are exactly right | `StrictScorer` |

**The words on the page.**

- A *weight* is one of the model's 135 million numbers.
- The *loss* says how wrong the guesses were. It is the cross-entropy: the 49,152 scores become chances that add
  up to 1, and the loss is minus the log of the chance given to the right token. It is near 0 when the model is sure
  and right, and large when it is wrong.
- A *gradient* says, for one weight, which way the loss goes up; each step moves the weight a little the other way.
  `backward()` finds all of them ([lesson 5](../docs/learn/05-training.md) shows how).
- *Clipping* caps the length of all the gradients together at 1, so one odd batch cannot throw training off.
  *AdamW* then moves every weight, each by a step size of its own.
- *Padding.* In training it goes on the right, after the text, where no real token looks at it. In testing, short
  prompts are padded on the left, so that every prompt ends in the last column, where the next token is read; a
  *cache* keeps what the model has already read, so each new token costs one short pass.
- *MoE* (mixture of experts) is one of the three kinds: a small router sends each token to 2 of 4 experts. In
  training it adds a second, small loss, the *balance loss*, which keeps the router from sending every token to the
  same expert. That loss is made only in training mode, so `fineTune` switches the model back to test mode at the
  end, even after an error.

The page is real code that runs: the train, evaluate and try jobs call it, and the tests check it against
PyTorch's numbers.

## The levels

The code reads from the top down: the page, then the parts it connects, then the jobs and files around them.

| Level | Where | What | May use |
|---|---|---|---|
| 1. core | `smalljson.core` | the one page | parts, foundations |
| 2. parts | `smalljson.parts.*` | the pieces the page connects; they compute, and never read or write files | other parts, foundations |
| 3. support | `smalljson.support.*` | the jobs, the files, making the practice data, the results tables | everything |
| foundations | the Maven modules [`math`](math/) and [`text`](text/) | numbers, tensors and gradients; JSON and strings, as Python writes them | nothing |

Two checks keep the levels honest. The build: a module sees only the modules it lists, so math code cannot use
the language model. And `LevelsTest`: the core and the parts never use support or files; the parts never use the
core; and inside the parts the way runs one way: layers, then the model, then the kinds.

**The parts**, in the order of the page:

| Package | What it holds |
|---|---|
| `parts.data` | the task (7 fields), one example (a message and its answer), the prompt text |
| `parts.tokenizer` | text to token numbers and back: SmolLM2's byte-level BPE |
| `parts.training` | batches (which examples go together, and padding), the learning-rate schedule, AdamW, the settings, the run log |
| `parts.model` | the transformer: token embeddings, 30 blocks of attention and feed-forward, a final norm, the output layer |
| `parts.layers` | weight tables and the model operations (linear, attention, softmax, ...), each with its gradient |
| `parts.kinds` | the three kinds of model, one folder each: `dense` (the model as it was pretrained), `looped` (the top layers run a second time; each extra pass adds gate × change to the numbers, and the gate is learned and starts at 0, so at first it adds nothing and the looped model starts out the same as the dense one), `moe` (in every second layer, the feed-forward part becomes 4 copies, the experts, and a small router picks 2 of them for each token) |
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
| The answer, the prompt | `task.py`, `prompt.py` | `parts.data` | the exact prompt and answer text |
| The practice data | `data.py`, `phrasing.py` | `support.practicedata` | all 4 shipped data files: the same bytes (SHA-256) |
| Gemini prompts and the checker | `gemini.py` | `support.gemini` | the prompts that were sent (SHA-256); the Python checker's exact verdict on 4,268 messages |
| The tokenizer | `tokenizer.py` | `parts.tokenizer` | Hugging Face's token numbers (132 tricky texts, 200 prompts, 4,000 messages); 400 texts with characters of every Unicode group; broken UTF-8 |
| Weight files, 16-bit numbers, the download | `weights.py`, `hub.py`, `engine/bfloat16.py` | `support.storage`, `math.numbers` | a file with every number type written by Python: Java reads it and writes the same bytes; PyTorch's 16-bit rounding |
| The engine | `engine/` | `math`, `parts.layers`, `parts.training` | each of 27 operations gives the Python engine's output and gradients; AdamW gives exactly the same bits |
| The three kinds of model | `architectures/` | `parts.model`, `parts.kinds` | Hugging Face's scores (within 0.0001) and greedy answer on a tiny model; cache, padding, loop and MoE starts, saving and loading |
| Training and testing | `training.py`, `evaluation.py` | `core`, `parts.training`, `parts.evaluation` | PyTorch's losses, gradients and weights after 2 steps, for all three kinds; Python's batches; every saved run in `runs/` scored again |
| The jobs, the results tables | the scripts, `results.py` | `support.cli`, `support.results` | the scripts' tests, end to end; the README and lesson tables rebuilt character for character |

Each Java test was also shown to fail on a planted mistake (a wrong sign, a missing word in a list, a changed
rounding rule). Where a test missed one, a new test was added until it was caught.

Some differences between Python and Java needed care:

- **Regular expressions.** In Python, `\w`, `\s` and `\d` match letters, spaces and digits of any language (and
  `\b`, the edge of a word, uses the same idea of a letter); in Java, by default, only the plain English ones. `text.PyRegex` writes them out as explicit lists, so the
  checker's patterns mean the same in both.
- **Characters.** Java keeps an emoji (and some rare letters) as two halves; Python as one character. The
  tokenizer works on whole characters, as Python does.
- **Broken text.** For the bytes `ED A0 80` (not valid UTF-8), Python writes three "�" and Java's own decoder one;
  the tokenizer's decoder follows Python's rule.
- **Rounding a printed number.** Python rounds a tie to the even digit (0.125 shows as 0.12); Java's
  `String.format` rounds it up. `text.PythonFormat` follows Python, so the results tables come out the same.

## Speed

Almost all of a training step is matrix multiplication. Python leaves it to NumPy's math library; here it is a
loop written by hand, in two versions:

- **Vector loops** (`math.VectorMatMul`), with the JDK's vector API: each step works on 4 numbers at once and
  keeps a 4 x 16 block of the result in the CPU's registers. The vector API is an "incubator" part of Java 17, so
  Java must be started with `--add-modules jdk.incubator.vector`. `java/smalljson.sh` does that.
- **Plain loops** (`math.MatMul`), used when that setting is missing. About 5 times slower.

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
  router starts with other numbers than NumPy's, as NumPy's differed from PyTorch's.
- **The last bits of the math.** The Java loops add numbers in another order than NumPy's library, and use fused
  multiply-adds. The results agree to about 6 digits, but a training run changes the weights hundreds of times,
  and lesson 8 shows that such tiny differences can move a run's test score by several points. So a Java run is
  a new sample of the same experiment, not a copy of a Python run.
- **Unicode versions.** Java 17 knows Unicode 13; Python 3.12 knows Unicode 15. A character added in between could
  be cut into tokens differently. None of the test texts has one.
- **Not ported:** the engine's `@` operator (no model uses it) and the lessons' Python examples.

## Where each Python file went

| Python | Java |
|---|---|
| `training.py` | `core.Core` (the loop, the step, the loss, the batch rows), `parts.training` (batches, schedule, settings, run log) |
| `evaluation.py` | `core.Core` (the answer loop and scoring), `parts.evaluation.StrictScorer`, `support.cli.Evaluate` (test files) |
| `task.py`, `prompt.py` | `parts.data` |
| `tokenizer.py` | `parts.tokenizer` (reading `tokenizer.json`: `support.storage.Checkpoint`) |
| `engine/tensor.py` | `math.Tensor`, with `MatMul`, `VectorMatMul` and `Broadcast` |
| `engine/bfloat16.py` | `math.numbers.BFloat16` |
| `engine/functions.py`, `engine/layers.py`, `engine/init.py` | `parts.layers` (random numbers: `math.random.SeededRandom`) |
| `engine/optim.py` | `parts.training.AdamW`, with `VectorAdamW` |
| `architectures/common/` | `parts.model`; `ModelKind` is in `parts.kinds`; writing answers token by token (`generate`) is `core.Core.write` |
| `architectures/dense/`, `looped/`, `moe/` | `parts.kinds.dense`, `parts.kinds.looped`, `parts.kinds.moe` |
| `checkpoint.py`, `weights.py`, `hub.py` | `support.storage` |
| `data.py`, `phrasing.py` | `support.practicedata` (the `.jsonl` files: `support.storage.JsonlFile`) |
| `gemini.py` | `support.gemini` |
| `results.py` | `support.results` |
| the scripts | `support.cli`, one job each |
