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

from smalljson.data import DatasetBuilder  # after the line above: needs the repo root on the path
from smalljson.tokenizer import ByteLevelBPETokenizer
from smalljson.training import Batcher


class Messages(Batcher):
    """A batcher that hands out the batch's messages instead of encoding them."""

    def encode(self, batch):
        return [example.message for example in batch]


def main():
    examples = DatasetBuilder(1).make_files(train=24, train_only=True)["train"]
    tokenizer = ByteLevelBPETokenizer.from_file(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    order = list(itertools.islice(iter(Messages(examples, tokenizer, 4, random.Random(0))), 15))
    ids, labels, real = next(iter(Batcher(examples, tokenizer, 4, random.Random(0))))
    out = ROOT / "tests" / "fixtures" / "java" / "batches.json"
    out.write_text(json.dumps({"batches": order, "first": {"ids": ids.tolist(), "labels": labels.tolist(),
                                                           "real": real.tolist()}}) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
