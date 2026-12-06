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

Python's regular expressions read `\w`, `\s`, `\d` and `\b` as "any letter, space or digit of any language";
Java's read them as plain English characters only. `smalljson.util.PyRegex` rewrites those four codes into
explicit character lists, so the checker's patterns mean the same thing in both languages.

The reference files come from `tests/fixtures/recorders/record_java_fixtures.py` (Python standard library only).

## Build, test, run

```bash
mvn -q -f java/pom.xml test                          # all Java tests
mvn -q -f java/pom.xml package -DskipTests           # builds java/target/smalljson.jar
java -jar java/target/smalljson.jar make-data data   # same files as: python3 make_data.py data
```

The tests read the shared files of the repo (`tests/fixtures`, `data`, `runs`), so they run from the repo's top
folder; Maven does that by itself.
