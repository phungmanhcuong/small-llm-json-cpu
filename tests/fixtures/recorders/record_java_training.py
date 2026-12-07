"""Record the Python batcher, so the Java version can be checked against it.

    python tests/fixtures/recorders/record_java_training.py     (from the repo root)

Writes tests/fixtures/java/batches.json: for 24 code-written examples (DatasetBuilder(1)), batches of 4 shuffled
with random.Random(0), the messages of the first 15 batches (two and a half passes over the data), and the token
numbers, labels and real-token flags of the first batch.
"""
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from smalljson.core.training import encode
from smalljson.parts.training import Batcher
from smalljson.support.checkpoint import read_tokenizer
from smalljson.support.data import DatasetBuilder  # after the line above: needs the repo root on the path


def main():
    examples = DatasetBuilder(1).make_files(train=24, train_only=True)["train"]
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    batches = itertools.islice(iter(Batcher(examples, 4, random.Random(0))), 15)
    order = [[example.message for example in batch] for batch in batches]
    ids, labels, real = encode(next(iter(Batcher(examples, 4, random.Random(0)))), tokenizer)
    out = ROOT / "tests" / "fixtures" / "java" / "batches.json"
    out.write_text(json.dumps({"batches": order, "first": {"ids": ids.tolist(), "labels": labels.tolist(),
                                                           "real": real.tolist()}}) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
