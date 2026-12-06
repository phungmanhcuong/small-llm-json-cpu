# Changelog

## 0.2.0 (6 December 2026)

The same results, rebuilt for learning: readable classes, PyTorch as the only library, and lessons with
diagrams.

- **One library.** [`dependencies.txt`](dependencies.txt) lists only PyTorch. A fresh install now has 10
  packages instead of 40. The model, the tokenizer, the weight-file reader and the downloader are written in
  this repo, so every part can be read.
- **Classes, one job each.** The code moved into the `smalljson/` package; see the
  [code tour](docs/code-tour.md). The scripts keep their names and options.
- **Proof that nothing changed.** Recorded before the change, checked after it:
  - the data files and the Gemini prompts have the same bytes;
  - the Gemini checker gives the same verdict on all 1,200 cases;
  - the tokenizer gives the same token numbers as Hugging Face's on 132 tricky texts, 200 full prompts,
    all 4,000 messages, and 20,000 random messy texts;
  - the model gives the same scores as Hugging Face's: the largest difference is 0.0, on a tiny model and
    on the real SmolLM2;
  - the three release models give the recorded answer to all 1,800 test messages (600 each);
  - scoring every saved run again gives byte-identical score files.
- **Found on the way.**
  - `transformers` 5 skips the tokenizer file's "split every digit" step. It makes no difference on this
    project's messages; our tokenizer follows the file.
  - The docs said the Gemini checker rejected "all 600" wrong pairs. There were 599: the shuffle gave one
    message its own answer back. The checker rejected all 599.
- **Lessons.** Nine lessons in [docs/learn/](docs/learn/) with diagrams, examples that the tests run, and
  questions; a [glossary](docs/glossary.md); a [code tour](docs/code-tour.md). The README has a picture of
  the whole project and a learning path.
- **Charts.** `make_results.py` also draws the loss and learning-rate charts of comparison 2 from `runs/`.
- **Speed.** Writing answers runs at about the same speed as before: 3% slower in total over the 1,800
  test messages on the training server.
- **Tests.** All tests are in `tests/`. CI runs them on the oldest supported setup (Python 3.10, PyTorch
  2.4.1) and the newest, with PyTorch as the only library.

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
