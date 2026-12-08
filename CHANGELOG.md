# Changelog

## 0.4.0: Java, a Matrix class and object-oriented programming applied (8 December 2026)

Java only. The program does the same work as before and writes the same files, bit for bit; the Python code did not
change.

- **A `Matrix` class** ([`Matrix.java`](java/math/src/main/java/smalljson/math/Matrix.java)): an array with its rows
  and columns, and the operations as methods: `a.times(b)`, `a.transpose()`, `a.plus(b)`, `a.minus(b)`,
  `a.scaled(2f)`. Before, a product was `MatMul.multiply(a, b, m, k, n)` on loose arrays.
- **More small classes in place of loose arrays:** `Shape` (a tensor's sizes), and in the new package
  [`parts.values`](java/llm/src/main/java/smalljson/parts/values/): `TokenIds`, `Positions`, the attention masks
  `CausalMask` and `PaddedMask`, and the rotary `Angles`. Each checks its sizes once, when it is made.
- **Polymorphism in place of `if`:** a step of the model's run is a `LayerStep.Plain` or a `LayerStep.Gated`; a mask
  is a `CausalMask` or a `PaddedMask` (no more "null means causal"); the matrix product and the AdamW loop each
  have a plain and a vector version behind one interface.
- **Private fields:** `Tensor`'s numbers and gradient (`data()`, `grad()`, `clearGrad()`, `setGrad()`),
  `LeftPaddedBatch`, `TopK`. `ModelConfig` never changes once built: `ModelConfig.builder()...build()` checks the
  settings.
- **A new lesson:** [lesson 10](docs/learn/10-oop-in-java.md) goes through the ideas of object-oriented programming
  on these classes, and says where each idea stops paying.

## 0.3.0: the key ideas on two pages (7 December 2026)

The code now shows the key ideas of a language model in two short pages, in Python and in Java, with the same
layout in both. The programs do the same work as before and write the same files, bit for bit; saved models load
as before.

- **The model page** (new): [`core/model.py`](smalljson/core/model.py) and
  [`Model.java`](java/llm/src/main/java/smalljson/core/Model.java) show how the model computes: token numbers, the
  embedding, the layers (attention, then feed-forward), the final norm, the scores, and writing one token at a time.
- **The training page:** [`core/training.py`](smalljson/core/training.py) (new in Python) and
  [`Training.java`](java/llm/src/main/java/smalljson/core/Training.java) (`Core.java` until now) show how the model
  learns: the loop, one step, the loss, an example as tokens; then answers and scoring.
- **One file per idea** below the pages (`parts`): attention, feed-forward, RMSNorm, rotary positions, block,
  cache, batch, schedule, AdamW, and so on. The model's classes hold the weights; the pages run them.
- **The Python package has the Java version's levels:** `smalljson/core/`, `parts/`, `support/` and `math/`. The
  scripts keep their names, options and output files. Imports changed: for example
  `from smalljson.core.training import fine_tune` replaces `Trainer`, and `write(model, ...)` from
  `smalljson.core.model` replaces `model.generate(...)`.
- **A test guards the levels** in both languages: the pages and the parts never read or write files, and the parts
  never use the pages.
- **The docs follow:** the code tour starts with the two pages and lists every idea with its Python file and its
  Java class.

## Java version, top-down (7 December 2026)

The Java code now reads from the top down. The program does the same work as before and writes the same files, bit
for bit.

- **One page shows how the model learns:** `Core.java` (since 0.3.0: [`Training.java`](java/llm/src/main/java/smalljson/core/Training.java)). It
  holds the training loop, one training step, the loss, how an example becomes a row of tokens (only the answer
  is scored), writing answers one token at a time, and scoring them. It is the real code that runs: the jobs call
  it, and the tests check it against PyTorch's numbers.
- **Three levels:** the page; the parts it connects (`smalljson.parts`); the jobs and the files around them
  (`smalljson.support`). A test checks that the page and the parts never use support or files, and that inside the
  parts the way runs one way: layers, then the model, then the kinds.
- **The Java guide follows the same order:** it starts with the page and a diagram, then goes down level by level.

## Java version in three modules (7 December 2026)

The Java code in [`java/`](java/) is now three modules, so the math lives apart from the language model. The
program does the same work as before and writes the same files, bit for bit.

- **`text`**: Python's JSON, strings, regular expressions, and numbers printed as text.
- **`math`**: tensors and their gradients, matrix multiply, number types, rounding and random numbers. It uses no
  other module, so math code cannot use LLM code: the build would fail.
- **`llm`**: everything about the language model, built on the other two: the data, tokenizer, weight files,
  layers, models, training, testing and the jobs.
- Five number helpers moved out of LLM classes into `math` (16-bit floats, unsigned numbers, Python's round,
  argmax and seeded random numbers), each with a test of its own.
- The runnable jar is still `java/target/smalljson.jar`, and CI now builds it too.

## Java version (7 December 2026)

The same project in Java 17, in [`java/`](java/), with no libraries (JUnit only for its tests).

- **Every script is a job of one Java command** (`java/smalljson.sh`): make-data, gemini-data, train, evaluate,
  try, export and make-results, with the same options and defaults. It reads and writes the same files as the
  Python version.
- **Checked against the Python version, not against itself.** Scripts in
  [`tests/fixtures/recorders/`](tests/fixtures/recorders/) recorded what the Python version gives; the Java tests
  compare with that:
  - the same data files and Gemini prompts, byte for byte, and the Python checker's verdict on 4,268 messages;
  - Hugging Face's token numbers, and its scores and answers on the tiny test model;
  - each of 27 engine operations gives the Python engine's output and gradients, and AdamW gives its exact bits;
  - PyTorch's losses, gradients and weights after two training steps, for all three kinds of model;
  - every saved run in `runs/` gets its published scores again, and the results tables come out the same.
- **The release models give the same answers.** On the training server, the three v0.1.0 release models answered
  all 1,800 test messages in Java exactly as recorded.
- **Speed.** The matrix multiply is written by hand, with the JDK's vector API. One training step of 8 examples
  took 6.13<!--dense_java/sec_per_step--> seconds on the training server, against 5.46<!--dense_c3/sec_per_step-->
  with NumPy.
- **Comparison 3 in Java:** three new runs in [`runs/`](runs/) (`dense_java`, `loop_java`, `moe_java`), with the
  settings of comparison 3.
- CI runs the Java tests too.

## 0.2.0 (6 December 2026)

The same project, rebuilt for learning: readable classes, one folder per kind of model, NumPy as the only
library, and lessons with diagrams.

- **No PyTorch.** [`dependencies.txt`](dependencies.txt) lists only NumPy, so a fresh install needs only 2
  packages (NumPy and pip), down from 10 with PyTorch and 40 in version 0.1. What PyTorch did is written in
  `smalljson/engine/` (since 0.3.0: [`math/`](smalljson/math/) and [`parts/layers/`](smalljson/parts/layers/)): numbers that remember how they were made (so `backward()` can find
  every gradient), the model's operations with their gradient formulas, weight tables, AdamW, gradient
  clipping, and 16-bit weights.
- **One folder per kind of model.** In `smalljson/architectures/` (since 0.3.0: [`parts/model/`](smalljson/parts/model/) and [`parts/kinds/`](smalljson/parts/kinds/)), `common/` holds
  the transformer that all three kinds share, and `dense/`, `looped/` and `moe/` hold one kind each.
- **Classes, one job each.** The code moved into the `smalljson/` package; see the
  [code tour](docs/code-tour.md). The scripts keep their names and options.
- **Proof that the engine computes what PyTorch did.** Recorded with PyTorch before it was removed
  ([`tests/fixtures/torch_reference/`](tests/fixtures/torch_reference/)), checked after:
  - every operation's gradient formula agrees with the measured change (nudge an input, watch the result);
  - on the tiny test model, one training batch gives PyTorch's losses (to 6 digits) and its gradients (to
    within 0.0002 of each table's largest number), for all three kinds; after two AdamW steps, at least 99 in
    100 weights agree to within 0.0001;
  - the tiny model's scores differ from Hugging Face's by less than 0.0001, and it writes the same answers;
  - rounding to 16 bits gives PyTorch's exact bits for 2,016 numbers.
- **Proof that nothing else changed.** Recorded before the change, checked after it:
  - the data files and the Gemini prompts have the same bytes;
  - the Gemini checker gives the same verdict on all 1,200 cases;
  - the tokenizer gives the same token numbers as Hugging Face's on 132 tricky texts, 200 full prompts,
    all 4,000 messages, and 20,000 random messy texts;
  - scoring every saved run again gives byte-identical score files.
- **The release models give the same answers.** Loaded by the NumPy code, the three v0.1.0 models wrote the
  recorded answer to all 1,800 test messages, in 815 seconds (808 with PyTorch).
- **Comparison 3: slower training.** The three kinds trained again on the NumPy code, with the settings of
  comparison 2. A step takes 1.3 to 1.5 times as long (dense 5.46<!--dense_c3/sec_per_step--> s instead of
  3.66<!--dense_c2/sec_per_step--> s), so in 8.5 minutes each kind sees fewer examples. The scores on new
  patterns were lower in these single runs: dense 84.5%<!--dense_c3/test_new--> (was 95.5%<!--dense_c2/test_new-->),
  gated looped 91.5%<!--loop_c3/test_new--> (was 93.0%<!--loop_v2/test_new-->), mixture of experts
  74.0%<!--moe_c3/test_new--> (was 83.5%<!--moe_c2/test_new-->). Checks show that this was chance, not the shorter
  training or the engine: with PyTorch's exact steps, NumPy dense got 82.0%<!--check_same_steps/test_new-->, but
  96.0%<!--check_nudge_2/test_new--> after a change of 1 part in 10,000 to its start weights; the exact 64-bit math
  got 81.5%<!--check_exact_math/test_new-->. See lesson 8, section 9. To make training faster, AdamW and gradient
  clipping run on all cores, and each weight table does one big matrix multiplication. (Spreading the other
  number-by-number math over the cores made the training server slower, so it was left out.)
- **Found on the way.**
  - `transformers` 5 skips the tokenizer file's "split every digit" step. It makes no difference on this
    project's messages; our tokenizer follows the file.
  - The docs said the Gemini checker rejected "all 600" wrong pairs. There were 599: the shuffle gave one
    message its own answer back. The checker rejected all 599.
  - NumPy 2 turns 32-bit numbers times one 64-bit NumPy number into 64-bit numbers. One such number in
    attention made the whole model run in 64 bits. NumPy 1 turns one unsigned 64-bit number plus a plain
    Python number into a float, which broke rounding a single number to 16 bits. Tests now catch both.
- **Lessons.** Nine lessons in [docs/learn/](docs/learn/) with diagrams, examples that the tests run, and
  questions; a [glossary](docs/glossary.md); a [code tour](docs/code-tour.md). The README has a picture of
  the whole project and a learning path. Lesson 5 shows how gradients are worked out, and how to check one.
- **Charts.** `make_results.py` also draws the loss and learning-rate charts of comparison 2 from `runs/`.
- **Tests.** All tests are in `tests/`. CI runs them on the oldest supported setup (Python 3.10, NumPy
  1.22.4) and the newest (Python 3.12, the newest NumPy), with NumPy as the only library.

## 0.1.0 (6 December 2026)

- **Release:** three models, one of each kind (dense, gated looped, mixture of experts), packed at 16 bits
  with their training record, scores and answers. See the release notes for each model's scores.
- **Data.** `make_data.py` writes the practice data: code picks each answer first, so every answer is
  right. Three test files: familiar patterns, new patterns and places, and Gemini-written messages.
  A second training set (data v2) adds made-up place names and more "quarter to" times.
- **Gemini messages.** 600 messages written by Gemini, each checked by code against its answer
  (`gemini_data.py`, `gemini/`).
- **Training.** `train.py` fine-tunes SmolLM2-135M-Instruct on a CPU within a time limit, and keeps
  a record of every step.
- **Three kinds of model.** `architectures.py`: dense, looped and mixture of experts. The first looped
  design failed (0% after 7 minutes) and was replaced by a gated design that starts from the dense
  model's answers.
- **Testing.** `evaluate.py` scores whole answers with a strict rule and saves every answer;
  `--rescore` scores saved answers again.
- **Evidence.** `runs/` holds the record and every answer of each run; `make_results.py` builds the
  README table from it, and a test fails if they disagree.
- **Fixes from three Gemini code reviews** (each review had one mistake planted on purpose, and each
  caught it): stricter scoring; no generation cache during training; the learning-rate schedule;
  padding skipped by the experts; and safer data building.
- **Docs.** README, `docs/how-it-works.md`, `docs/model-kinds.md` and `docs/lessons.md` (in 0.2 they became
  the lessons in [docs/learn/](docs/learn/)).
