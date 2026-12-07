"""Scoring must be strict, and must give the published scores again from the saved answers."""
import json
import shutil
from pathlib import Path

import pytest

from smalljson.core import training
from smalljson.parts.evaluation import StrictScorer
from smalljson.parts.layers import manual_seed
from smalljson.parts.model import LanguageModel, ModelConfig
from smalljson.support.checkpoint import read_tokenizer
from smalljson.support.data import DatasetBuilder, JsonlFile
from smalljson.support.evaluating import rescore, test_file

ROOT = Path(__file__).resolve().parent.parent
RIGHT = {"action": "pickup", "item": "box", "quantity": 3, "day": "Monday", "time": "17:30", "place": "Mill Lane",
         "urgent": True}
SCORER = StrictScorer()


def text(answer):
    return json.dumps(answer, separators=(",", ":"))


def test_only_the_whole_answer_counts():
    outputs = [text(RIGHT),  # right
               text({**RIGHT, "urgent": 1}),  # 1 is not true
               "Sure! " + text(RIGHT),  # extra words: not valid JSON
               text({k: v for k, v in RIGHT.items() if k != "day"}),  # a field missing
               text(RIGHT) + "<|im_end|>\nmore text"]  # the text after the end token is ignored
    result = SCORER.score([RIGHT] * len(outputs), outputs)
    assert result["exact"] == 2 / 5 and result["valid_json"] == 4 / 5
    assert result["fields"]["urgent"] == 3 / 5 and result["fields"]["day"] == 3 / 5


def test_saved_answers_give_the_published_scores_again(tmp_path):
    """Every runs/*/summary_strict.json is rebuilt from its predictions_*.jsonl, with the same numbers."""
    checked = 0
    for folder in sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir()):
        copy = tmp_path / folder.name
        copy.mkdir()
        for predictions in folder.glob("predictions_*.jsonl"):
            shutil.copy(predictions, copy)
        published = json.loads((folder / "summary_strict.json").read_text())
        again = rescore(copy)
        assert {k: v for k, v in again.items() if k != "rescored_from"} == \
            {k: v for k, v in published.items() if k != "rescored_from"}, folder.name
        checked += 1
    assert checked >= 11


def test_the_evaluator_answers_scores_and_saves(tmp_path):
    manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    tests = tmp_path / "test_tiny.jsonl"
    JsonlFile(tests).write(DatasetBuilder(3).make_files(train=5, train_only=True)["train"])
    result = test_file(model, tokenizer, tests, tmp_path, batch_size=2, max_new_tokens=6)
    saved = JsonlFile(tmp_path / "predictions_test_tiny.jsonl").rows()
    assert result["rows"] == 5 and len(saved) == 5 and result["exact"] == 0.0  # a random model gets nothing right
    assert all(isinstance(row["output"], str) for row in saved)


def test_scoring_refuses_missing_outputs():
    """Gemini review, round 1: a missing output was silently counted as wrong, and nothing to score crashed."""
    with pytest.raises(ValueError):
        SCORER.score([RIGHT, RIGHT], [text(RIGHT)])
    with pytest.raises(ValueError):
        SCORER.score([], [])


def test_a_short_trial_run_keeps_its_own_file(tmp_path):
    """Gemini review, round 2: --limit wrote predictions_<test>.jsonl, the name of the full test's answers."""
    manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    tests = tmp_path / "test_tiny.jsonl"
    JsonlFile(tests).write(DatasetBuilder(4).make_files(train=4, train_only=True)["train"])
    test_file(model, tokenizer, tests, tmp_path, batch_size=2, max_new_tokens=2, limit=2)
    assert (tmp_path / "predictions_test_tiny_first2.jsonl").exists()
    assert not (tmp_path / "predictions_test_tiny.jsonl").exists()


def test_a_field_written_twice_or_nan_is_not_valid_json():
    """Gemini review, round 3: Python's JSON reader keeps the last copy of a field, and accepts NaN."""
    twice = text(RIGHT)[:-1] + ',"action":"cancel"}'
    assert SCORER.parse(twice) is None
    assert SCORER.parse(text({**RIGHT, "quantity": 1}).replace("1", "NaN", 1)) is None


def test_saved_answers_say_whether_the_model_finished(tmp_path, monkeypatch):
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    end = tokenizer.token_id(training.FORMAT.END)  # in each batch of 2, the first answer ends with the end token; the second runs out of room
    monkeypatch.setattr(training, "write",
                        lambda model, prompts, **_: [[90, end] if i % 2 == 0 else [90, 91] for i in range(len(prompts))])
    tests = tmp_path / "test_tiny.jsonl"
    JsonlFile(tests).write(DatasetBuilder(3).make_files(train=4, train_only=True)["train"])
    test_file(model, tokenizer, tests, tmp_path, batch_size=2, max_new_tokens=2)
    saved = JsonlFile(tmp_path / "predictions_test_tiny.jsonl").rows()
    assert [row["finished"] for row in saved] == [True, False, True, False]


def test_the_evaluator_refuses_a_batch_below_1_and_a_negative_limit(tmp_path):
    """Gemini review of the NumPy version, round 1: batch 0 crashed with a confusing error, and limit -1 tested
    every row but the last."""
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    with pytest.raises(ValueError, match="batch"):
        training.answers(None, tokenizer, ["x"], batch_size=0)
    tests = tmp_path / "test_tiny.jsonl"
    JsonlFile(tests).write(DatasetBuilder(4).make_files(train=4, train_only=True)["train"])
    with pytest.raises(ValueError, match="limit"):
        test_file(None, tokenizer, tests, tmp_path, batch_size=2, limit=-1)


def test_the_evaluator_writes_in_test_mode():
    """Gemini review of the NumPy version, round 5: after a training step the model stayed in training mode
    while it wrote answers."""
    manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).train()
    tokenizer = read_tokenizer(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    training.answers(model, tokenizer, [training.FORMAT.prompt("Pick up 3 boxes")], batch_size=2, max_new_tokens=2)
    assert not model.training
