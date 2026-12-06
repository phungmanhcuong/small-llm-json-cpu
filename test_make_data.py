"""The data maker must write right answers, the same bytes every time, and keep the test files apart."""
import json
import subprocess
import sys
from pathlib import Path

import make_data as md

HERE = Path(__file__).resolve().parent


def test_time_phrases_say_the_right_time():
    assert {"17:30", "5:30 pm", "5:30pm", "half past 5 in the evening"} <= set(md.time_phrases(17, 30))
    assert {"noon", "midday", "12 pm"} <= set(md.time_phrases(12, 0))
    assert "quarter to 5 in the evening" in md.time_phrases(16, 45)
    assert "quarter past 9 in the morning" in md.time_phrases(9, 15)
    assert not any(p.startswith("quarter to 12") for p in md.time_phrases(11, 45))
    assert "8 o'clock in the morning" in md.time_phrases(8, 0)


def test_quantity_phrases():
    assert md.quantity_phrases(12) == ["12", "twelve", "a dozen"]
    assert md.quantity_phrases(1) == ["1", "one", "a", "a single"]


def make(folder):
    subprocess.run([sys.executable, str(HERE / "make_data.py"), str(folder), "--train", "300", "--test", "60"],
                   check=True, capture_output=True)
    return {name: [json.loads(line) for line in open(folder / f"{name}.jsonl")]
            for name in ("train", "test_same", "test_new")}


def test_files(tmp_path):
    files = make(tmp_path / "a")
    messages = [row["message"] for rows in files.values() for row in rows]
    assert len(messages) == len(set(messages)), "a message appears twice"
    for rows in files.values():
        for row in rows:
            assert row["answer"]["place"].lower() in row["message"].lower()
            assert list(row["answer"]) == ["action", "item", "quantity", "day", "time", "place", "urgent"]
    assert not {row["answer"]["place"] for row in files["train"]} & set(md.NEW_PLACES)
    assert {row["answer"]["place"] for row in files["test_new"]} <= set(md.NEW_PLACES)
    assert {row["answer"]["place"] for row in files["test_same"]} <= set(md.TRAIN_PLACES)
    # the new sentence patterns never reach the training file
    for marker in ("Booking request", "Note for the driver", "ideally", "Just checking"):
        assert not any(marker.lower() in row["message"].lower() for row in files["train"])


def test_same_seed_same_bytes(tmp_path):
    make(tmp_path / "a")
    make(tmp_path / "b")
    for name in ("train", "test_same", "test_new"):
        assert (tmp_path / "a" / f"{name}.jsonl").read_bytes() == (tmp_path / "b" / f"{name}.jsonl").read_bytes()


def test_varied_training_data_never_holds_a_test_message(tmp_path):
    make(tmp_path / "base")
    subprocess.run([sys.executable, str(HERE / "make_data.py"), str(tmp_path / "v2"), "--train-only", "--train", "400",
                    "--seed", "7", "--varied-places", "0.5", "--quarter-to", "0.2", "--avoid",
                    str(tmp_path / "base" / "test_same.jsonl"), str(tmp_path / "base" / "test_new.jsonl")],
                   check=True, capture_output=True)
    rows = [json.loads(line) for line in (tmp_path / "v2" / "train.jsonl").read_text().splitlines()]
    tests = {json.loads(line)["message"] for name in ("test_same", "test_new")
             for line in (tmp_path / "base" / f"{name}.jsonl").read_text().splitlines()}
    assert not (tmp_path / "v2" / "test_same.jsonl").exists()
    assert not any(row["message"] in tests for row in rows)
    assert not any(row["answer"]["place"] in md.NEW_PLACES for row in rows)
    made_up = sum(row["answer"]["place"] not in md.TRAIN_PLACES for row in rows)
    assert 0.35 < made_up / len(rows) < 0.65
    assert sum("quarter to" in row["message"].lower() for row in rows) / len(rows) > 0.15
