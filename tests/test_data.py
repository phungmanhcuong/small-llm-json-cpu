"""The data maker must write right answers, the same bytes every time, and keep the test files apart."""
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from smalljson.parts.data.task import FIELDS, Answer
from smalljson.support.data import (
    NEW_PLACES,
    TRAIN_PATTERNS,
    TRAIN_PLACES,
    AnswerSampler,
    DatasetBuilder,
    JsonlFile,
    MessageWriter,
)
from smalljson.support.gemini import MessageChecker
from smalljson.support.phrasing import Phrasebook

ROOT = Path(__file__).resolve().parent.parent
BOOK = Phrasebook()
# SHA-256 of the shipped files, recorded before the 0.2 refactor. The same seed must give the same bytes forever,
# or the published scores would no longer match the data that anyone can rebuild.
SHIPPED = {
    "train": "e594a4bec1867a8db345ce2f314d4c3004104cb614810faf7e999e211b374647",
    "test_same": "026033fc8c84f8c0d196f458958f700a27ac0f84d1f89b473acebe48e87df572",
    "test_new": "dd4b076a16d590d39f9a0d1005bdca16c0574a9e6c85627da373d60eead9c190",
    "v2_train": "fe55eacefd1af6549a79ff8ce65bc5672490c008e3e191f0c7e7ea510c03d579",
}


def file_hash(examples, tmp_path, name):
    path = tmp_path / f"{name}.jsonl"
    JsonlFile(path).write(examples)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_time_phrases_say_the_right_time():
    assert {"17:30", "5:30 pm", "5:30pm", "half past 5 in the evening"} <= set(BOOK.time_phrases(17, 30))
    assert {"noon", "midday", "12 pm"} <= set(BOOK.time_phrases(12, 0))
    assert "quarter to 5 in the evening" in BOOK.time_phrases(16, 45)
    assert "quarter past 9 in the morning" in BOOK.time_phrases(9, 15)
    assert not any(p.startswith("quarter to 12") for p in BOOK.time_phrases(11, 45))
    assert "8 o'clock in the morning" in BOOK.time_phrases(8, 0)


def test_quantity_phrases():
    assert BOOK.quantity_phrases(12) == ["12", "twelve", "a dozen"]
    assert BOOK.quantity_phrases(1) == ["1", "one", "a", "a single"]


def test_shipped_files_have_their_recorded_bytes(tmp_path):
    files = DatasetBuilder(20261206).make_files()
    for name in ("train", "test_same", "test_new"):
        assert file_hash(files[name], tmp_path, name) == SHIPPED[name], name
    avoid = [m for f in ("test_same", "test_new") for m in (e.message for e in files[f])]
    avoid += JsonlFile(ROOT / "gemini" / "gemini_test.jsonl").messages()
    v2 = DatasetBuilder(20261207, avoid).make_files(varied=0.5, quarter_to=0.2, train_only=True)
    assert list(v2) == ["train"]
    assert file_hash(v2["train"], tmp_path, "v2_train") == SHIPPED["v2_train"]


def test_files_say_their_answers_and_keep_tests_apart():
    files = DatasetBuilder(20261206).make_files(train=300, test=60)
    messages = [e.message for examples in files.values() for e in examples]
    assert len(messages) == len(set(messages)), "a message appears twice"
    for examples in files.values():
        for example in examples:
            assert example.answer.place.lower() in example.message.lower()
            assert list(example.to_dict()["answer"]) == list(FIELDS)
    assert not {e.answer.place for e in files["train"]} & set(NEW_PLACES)
    assert {e.answer.place for e in files["test_new"]} <= set(NEW_PLACES)
    assert {e.answer.place for e in files["test_same"]} <= set(TRAIN_PLACES)
    for marker in ("Booking request", "Note for the driver", "ideally", "Just checking"):  # new patterns only
        assert not any(marker.lower() in e.message.lower() for e in files["train"])


def test_varied_training_data_never_holds_a_test_message():
    base = DatasetBuilder(20261206).make_files(train=300, test=60)
    tests = [e.message for name in ("test_same", "test_new") for e in base[name]]
    rows = DatasetBuilder(7, tests).make_files(train=400, varied=0.5, quarter_to=0.2, train_only=True)["train"]
    assert not any(DatasetBuilder.same_text(e.message) in {DatasetBuilder.same_text(t) for t in tests} for e in rows)
    assert not any(e.answer.place in NEW_PLACES for e in rows)
    made_up = sum(e.answer.place not in TRAIN_PLACES for e in rows)
    assert 0.35 < made_up / len(rows) < 0.65
    assert sum("quarter to" in e.message.lower() for e in rows) / len(rows) > 0.15


def test_command_line(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "make_data.py"), str(tmp_path), "--train", "30", "--test", "5"],
                          capture_output=True, text=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert [len(JsonlFile(tmp_path / f"{n}.jsonl").rows()) for n in ("train", "test_same", "test_new")] == [30, 5, 5]
    refused = subprocess.run([sys.executable, str(ROOT / "make_data.py"), str(tmp_path), "--train-only"],
                             capture_output=True, text=True, cwd=ROOT, check=False)
    assert refused.returncode != 0 and "--avoid" in refused.stderr
    assert json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])["answer"]


def test_quarter_to_needs_a_time_that_can_be_said_that_way():
    answer = Answer("pickup", "box", 3, "Monday", "14:00", "Mill Lane", False)
    with pytest.raises(ValueError, match="quarter to"):
        MessageWriter(TRAIN_PATTERNS).write(random.Random(0), answer, quarter_to=True)


def test_quarter_to_12_is_never_used_at_either_end_of_the_day():
    """Gemini review, round 6: 23:45 became "quarter to 12 in the evening". (The data only uses 08:00 to 19:45,
    so no file changes.) The data maker, the phrasebook and the Gemini checker now share one rule."""
    for hour in (11, 23):
        assert not any("quarter to" in phrase for phrase in Phrasebook.time_phrases(hour, 45)), hour
    # The checker still accepts "quarter to noon" and "quarter to 12 in the morning" for 11:45: those are clear.
    assert not any("quarter to" in form for form in MessageChecker().time_forms(23, 45))
    assert AnswerSampler.QUARTER_TO_HOURS == (8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19)


def test_a_file_that_cannot_be_filled_stops_with_an_error():
    """Gemini review, round 7: build() looped for ever when the sampler and the writer could not make enough
    different messages."""
    class SameMessage:  # a message writer that always writes the same message
        @staticmethod
        def write(rng, answer, quarter_to=False):
            return "Pick up 3 boxes."
    with pytest.raises(ValueError, match="different messages"):
        DatasetBuilder(0).build(2, AnswerSampler(TRAIN_PLACES), SameMessage())
