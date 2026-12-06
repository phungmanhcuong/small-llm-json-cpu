# small-llm-json-cpu, Java version

The same project as the Python version in the folder above, written in Java 17 with no libraries:
the tokenizer, the weight files, the three kinds of model, training and testing are all written by hand.
JUnit is used only by the tests.

**Work in progress.** Done so far:

| Part | Java | Checked against |
|---|---|---|
| Python's random numbers (`random.Random`) | `smalljson.util.PythonRandom` | numbers recorded from Python, 6 seeds |
| Python's JSON text (`json.dumps`, `repr` of floats) | `smalljson.util.Json`, `PythonFloat` | texts recorded from Python, 900+ floats |

The reference files come from `tests/fixtures/recorders/record_java_fixtures.py` (Python standard library only).

## Build and test

```bash
mvn -q -f java/pom.xml test
```

The tests read the shared files of the repo (`tests/fixtures`, `data`, `runs`), so they run from the repo's top
folder; Maven does that by itself.
