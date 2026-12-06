# Changelog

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
- **Docs.** README, [docs/how-it-works.md](docs/how-it-works.md), [docs/model-kinds.md](docs/model-kinds.md)
  and [docs/lessons.md](docs/lessons.md).
