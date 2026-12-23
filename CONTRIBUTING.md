# Contributing

## Set up

You need Python 3.10 or newer.

```bash
git clone https://github.com/phungmanhcuong/small-llm-json-cpu && cd small-llm-json-cpu
python3 -m venv .venv && .venv/bin/pip install -r dependencies.txt pytest ruff
```

## Check your change

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest -q         # no download; a tiny model is in tests/fixtures
mvn -q -f java/pom.xml package        # only if you changed java/
```

## Rules

- **A number in the documents names its source.** `tests/test_docs.py` compares it with the files in `runs/`.
- **NumPy is the only library** the project needs. Keep it that way.
- **Python and Java give the same answer.** A change to the engine goes into both.
- Do not commit model weights.
