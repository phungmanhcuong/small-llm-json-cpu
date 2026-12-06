# small-llm-json-cpu, Java version

The same project as the Python version in the folder above, written in Java 17 with no libraries. The data
maker, the Gemini checker, the tokenizer, the weight files, the engine that finds gradients, the three kinds of
model, training and testing are all written by hand. JUnit is used only by the tests.

Each Python script is a job of one Java command, with the same options and the same defaults. The Java version
reads and writes the same files as the Python version: the data, the model folders, the run records, the
results tables.

## Build, test, run

You need Java 17 and Maven.

```bash
mvn -q -f java/pom.xml test                          # all Java tests (the math twice: vector and plain loops)
mvn -q -f java/pom.xml package -DskipTests           # builds java/target/smalljson.jar
java/smalljson.sh --help                             # the jobs
```

`java/smalljson.sh` starts Java with the two settings it is fastest with (see [Speed](#speed)).

| Java job | Python script | What it does |
|---|---|---|
| `make-data` | `make_data.py` | write the practice data (the same bytes) |
| `gemini-data prompts` / `check` | `gemini_data.py` | write the Gemini prompts, or keep the Gemini replies that pass the checker |
| `train` | `train.py` | fine-tune a model (dense, loop or moe) within a time limit |
| `evaluate` | `evaluate.py` | test a model, or score saved answers again (`--rescore`) |
| `try` | `try_model.py` | try a model on your own messages |
| `export` | `export_model.py` | pack a model for a release, with 16-bit weights |
| `make-results` | `make_results.py` | rebuild the results tables and charts from `runs/` (`--check` to compare) |

For example, one run of comparison 3:

```bash
java/smalljson.sh train --data data --extra gemini/gemini_train.jsonl --arch moe --schedule time --minutes 8.5 \
    --steps 10000 --out model_moe
java/smalljson.sh evaluate --model model_moe --tests data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

A run made by the Java version says `"implementation": "java"` in its `run.json`.

## How the code is organized

The Java code is three modules (separate Maven projects), so the math lives apart from the language model:

| Module | What it holds | Uses |
|---|---|---|
| [`text/`](text/) | Python's JSON, strings, regular expressions, and numbers printed as text | nothing |
| [`math/`](math/) | tensors and their gradients, matrix multiply, number types (bfloat16, float16), rounding, random numbers, the worker threads | nothing |
| [`llm/`](llm/) | everything about the language model: the data, the Gemini checker, the tokenizer, weight files, the layers, the three kinds of model, training, testing, the results tables, the jobs | `text` and `math` |

The build enforces the last column. A module can only see the modules it lists, so math code that tried to use
LLM code would not compile. The jar `java/target/smalljson.jar` holds all three.

The model's own operations (softmax, attention, RMS norm, ...) and the AdamW optimizer are part of the model, so
they live in `llm`, built on the tensor from `math`. This is where each part of the Python engine went:

| Python | Java module | Java class |
|---|---|---|
| `engine/tensor.py` | `math` | `smalljson.math.Tensor` (with `MatMul`, `VectorMatMul` and `Broadcast`) |
| `engine/bfloat16.py` | `math` | `smalljson.math.numbers.BFloat16` |
| `engine/functions.py` | `llm` | `smalljson.layers.Functions` |
| `engine/layers.py` | `llm` | `smalljson.layers`: `Module`, `Parameter`, `Linear`, `Embedding`, `ModuleList` |
| `engine/init.py` | `llm` | `smalljson.layers.Init`, which draws from `smalljson.math.random.SeededRandom` |
| `engine/optim.py` | `llm` | `smalljson.training.AdamW` (with `VectorAdamW`) |

Every other Python file keeps its name as a package in `llm`: `data.py` is `smalljson.data`, `tokenizer.py` is
`smalljson.tokenizer`, and so on.

## How it was checked

The Java version is checked against what the Python version made, not against itself. Small Python scripts in
[`tests/fixtures/recorders/`](../tests/fixtures/recorders/) (the ones named `record_java_*`) recorded the Python
version's results into [`tests/fixtures/java/`](../tests/fixtures/java/); the Java tests compare with those files,
and with the files the Python tests already used (Hugging Face's and PyTorch's own numbers).

| Part | Python | Java | Checked against |
|---|---|---|---|
| Python's random numbers | `random.Random` | `math.random.PythonRandom` | numbers recorded from Python, 6 seeds |
| Python's JSON text | `json.dumps`, float `repr` | `text.Json`, `text.PythonFloat` | texts recorded from Python, 900+ floats |
| The answer, the prompt | `task.py`, `prompt.py` | `task` | the exact prompt and answer text |
| The practice data | `data.py`, `phrasing.py` | `data` | all 4 shipped data files: the same bytes (SHA-256) |
| Gemini prompts and the checker | `gemini.py` | `gemini` | the prompts that were sent (SHA-256); the Python checker's exact verdict on 4,268 messages |
| The tokenizer | `tokenizer.py` | `tokenizer` | Hugging Face's token numbers (132 tricky texts, 200 prompts, 4,000 messages); 400 texts with characters of every Unicode group; broken UTF-8 |
| Weight files, 16-bit numbers, the download | `weights.py`, `hub.py` | `weights`, `hub`, `math.numbers` | a file with every number type written by Python: Java reads it and writes the same bytes; PyTorch's 16-bit rounding |
| The engine | `engine/` | `math`, `layers`, `training` | each of 27 operations gives the Python engine's output and gradients; AdamW gives exactly the same bits |
| The three kinds of model | `architectures/` | `architectures` | Hugging Face's scores (within 0.0001) and greedy answer on a tiny model; cache, padding, loop and MoE starts, saving and loading |
| Training and testing | `training.py`, `evaluation.py` | `training`, `evaluation` | PyTorch's losses, gradients and weights after 2 steps, for all three kinds; Python's batches; every saved run in `runs/` scored again |
| The jobs, the results tables | the scripts, `results.py` | `cli`, `results` | the scripts' tests, end to end; the README and lesson tables rebuilt character for character |

Each Java test was also shown to fail on a planted mistake (a wrong sign, a missing word in a list, a changed
rounding rule). Where a test missed one, a new test was added until it was caught.

Some differences between Python and Java needed care:

- **Regular expressions.** Python reads `\w`, `\s`, `\d` and `\b` as letters, spaces and digits of any language;
  Java reads them as plain English characters only. `text.PyRegex` writes them out as explicit lists, so the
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
