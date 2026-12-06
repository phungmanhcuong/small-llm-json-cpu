# small-llm-json-cpu, Java version

The same project as the Python version in the folder above, written in Java 17 with no libraries:
the tokenizer, the weight files, the three kinds of model, training and testing are all written by hand.
JUnit is used only by the tests.

**Work in progress.** Done so far:

| Part | Java | Checked against |
|---|---|---|
| Python's random numbers (`random.Random`) | `smalljson.util.PythonRandom` | numbers recorded from Python, 6 seeds |
| Python's JSON text (`json.dumps`, `repr` of floats) | `smalljson.util.Json`, `PythonFloat` | texts recorded from Python, 900+ floats |
| The answer, the prompt format (`task.py`, `prompt.py`) | `smalljson.task` | the exact prompt and answer text |
| Making the practice data (`data.py`, `phrasing.py`, `make_data.py`) | `smalljson.data`, job `make-data` | the SHA-256 of all 4 shipped data files: same bytes as Python |
| Gemini prompts and the message checker (`gemini.py`, `gemini_data.py`) | `smalljson.gemini`, job `gemini-data` | the prompts that were sent (SHA-256), and the Python checker's exact verdict on 4,268 messages |

| The tokenizer (`tokenizer.py`) | `smalljson.tokenizer` | Hugging Face's own token numbers (132 tricky texts, 200 prompts, 4,000 messages), 400 texts with characters of every Unicode group, Python's handling of broken UTF-8 |

| Weight files, 16-bit numbers, the downloader (`weights.py`, `engine/bfloat16.py`, `hub.py`) | `smalljson.weights`, `smalljson.hub` | a file with every number type written by Python: Java reads it and writes the same bytes; PyTorch's 16-bit rounding; the format checks |

| The engine: tensors, gradients, the model operations, AdamW (`engine/`) | `smalljson.engine` | each of 27 operations gives the Python engine's output and gradients on the same inputs; AdamW gives exactly the same bits |

| The three kinds of model, writing answers, model folders (`architectures/`, `checkpoint.py`) | `smalljson.architectures`, `smalljson.checkpoint` | Hugging Face's own scores (within 0.0001) and greedy answer on a tiny model; cache and padding give the same answers; loop and MoE start with the dense answers; save and load, 16-bit, version 0.1 folders |

| Training and testing (`training.py`, `evaluation.py`) | `smalljson.training`, `smalljson.evaluation` | PyTorch's losses, gradients and weights after 2 steps, for all three kinds; Python's batches; every saved run in `runs/` scored again with the same results |

| The jobs and the results tables (`train.py`, `evaluate.py`, `try_model.py`, `export_model.py`, `make_results.py`, `results.py`) | `smalljson.cli`, `smalljson.results` | the scripts' tests, end to end; the README and lesson tables rebuilt character for character; Python's number formats on 428 numbers |

Python's regular expressions read `\w`, `\s`, `\d` and `\b` as "any letter, space or digit of any language";
Java's read them as plain English characters only. `smalljson.util.PyRegex` rewrites those four codes into
explicit character lists, so the checker's patterns mean the same thing in both languages.

The reference files come from `tests/fixtures/recorders/record_java_fixtures.py` (Python standard library only).

## Speed

Almost all of a training step is matrix multiplication. Python leaves it to NumPy's math library; here it is a
loop written by hand. Two versions:

- **Vector loops** (`VectorMatMul`), with the JDK's vector API: each step works on 4 numbers at once and keeps a
  4 x 16 block of the result in the CPU's registers. The vector API is an "incubator" part of Java 17, so Java must
  be started with `--add-modules jdk.incubator.vector`. `java/smalljson.sh` does that.
- **Plain loops** (`MatMul`), used when that switch is missing. About 5 times slower.

Both add up every number in the same order whatever the number of threads, so a result never depends on it.

Measured on an Apple M1 Pro (8 threads), one training step of the real model (8 examples, about 740 tokens):

| | seconds per step |
|---|---|
| plain loops, Java's default garbage collector | 16 |
| vector loops, default garbage collector | 4.4 to 7.6 (slower each step) |
| vector loops, the "parallel" garbage collector (`-XX:+UseParallelGC`) | 4.4 to 5.0 |
| ... and the other loops (norms, SiLU, adding) spread over the threads too | 3.8 |

The default collector (G1) treats every table over 2 MB as a special "huge" object, and most of this model's
temporary tables are 2 to 5 MB; its pauses grew with every step. The parallel collector has no such case.

## Build, test, run

```bash
mvn -q -f java/pom.xml test                          # all Java tests (the math twice: vector and plain loops)
mvn -q -f java/pom.xml package -DskipTests           # builds java/target/smalljson.jar
java/smalljson.sh --help                             # the jobs
```

Each job does what one Python script does, with the same options and defaults:

| Java job | Python script | What it does |
|---|---|---|
| `make-data` | `make_data.py` | write the practice data (the same bytes) |
| `gemini-data prompts` / `check` | `gemini_data.py` | write the Gemini prompts, or keep the Gemini replies that pass the checker |
| `train` | `train.py` | fine-tune a model (dense, loop or moe) within a time limit |
| `evaluate` | `evaluate.py` | test a model, or score saved answers again (`--rescore`) |
| `try` | `try_model.py` | try a model on your own messages |
| `export` | `export_model.py` | pack a model for a release, with 16-bit weights |
| `make-results` | `make_results.py` | rebuild the results tables and charts from `runs/` (`--check` to compare) |

For example, the comparison runs: `java/smalljson.sh train --arch moe --schedule time --minutes 8.5 --extra
gemini/gemini_train.jsonl --out model_moe`, then `java/smalljson.sh evaluate --model model_moe --tests
data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl`. A run made by the Java version says
`"implementation": "java"` in its run.json.

The tests read the shared files of the repo (`tests/fixtures`, `data`, `runs`), so they run from the repo's top
folder; Maven does that by itself.
