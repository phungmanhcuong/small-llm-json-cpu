"""Testing a model on files: the test files in, the answers and the scores out."""
import json
import time
from pathlib import Path

from smalljson.core.training import FORMAT, answers, score
from smalljson.parts.evaluation import StrictScorer
from smalljson.support.data import JsonlFile


def output_name(path, limit=0):
    """The name a test's answers are saved under: a short trial run gets its own name, so it can never be mistaken
    for the whole test (predictions_test_new_first10.jsonl, not predictions_test_new.jsonl)."""
    return Path(path).stem + (f"_first{limit}" if limit else "")


def test_file(model, tokenizer, path, out_folder, *, shots=(), batch_size=32, max_new_tokens=72, limit=0):
    """Answers the messages of a test file, saves predictions_<name>.jsonl, and returns the scores. limit 0 means
    every row; a positive limit, the first `limit` rows. shots: worked examples, for the untrained model only."""
    if limit < 0:
        raise ValueError("limit must be 0 (every row) or more")
    examples = JsonlFile(path).examples()[:limit or None]
    started = time.monotonic()
    prompts = [FORMAT.prompt(example.message, shots) for example in examples]
    written = answers(model, tokenizer, prompts, batch_size, max_new_tokens)
    result = score(examples, written)
    result["seconds"] = round(time.monotonic() - started, 1)
    JsonlFile(Path(out_folder) / f"predictions_{output_name(path, limit)}.jsonl").write_rows(
        {"message": e.message, "answer": e.answer.to_dict(), "output": w.text, "finished": w.finished}
        for e, w in zip(examples, written))
    return result


test_file.__test__ = False  # not a test, whatever pytest thinks of the name


def rescore(folder):
    """Score the saved answers of a folder again (no model needed) and write summary_strict.json. Each file gets
    its own entry, so a short trial run's file (predictions_test_new_first10.jsonl) is never mixed into the whole
    test's score."""
    scorer = StrictScorer()
    summary = {"rescored_from": str(folder)}
    for path in sorted(Path(folder).glob("predictions_*.jsonl")):
        rows = JsonlFile(path).rows()
        summary[path.stem.removeprefix("predictions_")] = scorer.score([r["answer"] for r in rows],
                                                                       [r["output"] for r in rows])
    (Path(folder) / "summary_strict.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary
