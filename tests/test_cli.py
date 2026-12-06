"""The command-line scripts, end to end, on a tiny random model that uses the real tokenizer (no download)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from smalljson.architectures import Dense, LanguageModel, ModelConfig
from smalljson.checkpoint import Checkpoint
from smalljson.data import DatasetBuilder, JsonlFile
from smalljson.engine import manual_seed

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT, check=False)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """A tiny dense model folder and a little data, shared by the tests below."""
    folder = tmp_path_factory.mktemp("lab")
    manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8))
    Checkpoint(folder / "base").save(model, Dense(), TOKENIZER)
    files = DatasetBuilder(5).make_files(train=16, test=4)
    for name, examples in files.items():
        JsonlFile(folder / "data" / f"{name}.jsonl").write(examples)
    return folder


def test_train_a_new_kind_then_continue_it(lab):
    done = run("train.py", "--data", lab / "data", "--model", lab / "base", "--out", lab / "moe", "--arch", "moe",
               "--steps", "2", "--batch", "4", "--threads", "2")
    assert done.returncode == 0, done.stderr
    run_record = json.loads((lab / "moe" / "run.json").read_text())
    assert run_record["arch"]["arch"] == "moe" and run_record["steps_done"] == 2
    assert Checkpoint(lab / "moe").kind().name == "moe"
    again = run("train.py", "--data", lab / "data", "--model", lab / "moe", "--arch", "moe", "--speedtest", "1",
                "--batch", "4", "--threads", "2")
    assert again.returncode == 0 and "SPEED" in again.stdout, again.stderr


def test_a_model_of_another_kind_is_refused(lab):
    """Gemini review, round 1: train.py used to convert an MoE model again, or save it as dense."""
    if not (lab / "moe").exists():
        test_train_a_new_kind_then_continue_it(lab)
    refused = run("train.py", "--data", lab / "data", "--model", lab / "moe", "--out", lab / "wrong", "--steps", "1")
    assert refused.returncode != 0 and "already a moe model" in refused.stderr
    assert not (lab / "wrong").exists()


def test_continuing_records_the_settings_really_used(lab):
    """Gemini review, round 2: continuing a 4-expert model with --experts 8 trained 4 experts but recorded 8."""
    if not (lab / "moe").exists():
        test_train_a_new_kind_then_continue_it(lab)
    done = run("train.py", "--data", lab / "data", "--model", lab / "moe", "--out", lab / "moe_more", "--arch", "moe",
               "--experts", "8", "--steps", "1", "--batch", "4", "--threads", "2")
    assert done.returncode == 0, done.stderr
    assert json.loads((lab / "moe_more" / "run.json").read_text())["settings"]["experts"] == 4


def test_the_record_keeps_the_command_line_and_the_trainer_settings(lab):
    """Gemini review, round 6: train.py wrote the command line over the trainer's own settings in run.json."""
    if not (lab / "moe").exists():
        test_train_a_new_kind_then_continue_it(lab)
    record = json.loads((lab / "moe" / "run.json").read_text())
    assert record["settings"]["balance"] == record["training_settings"]["balance_weight"] == 0.01


def test_the_clock_schedule_is_not_capped_at_60_steps_and_bad_values_are_refused(lab):
    """Gemini review, round 2: without --steps, --schedule time stopped at 60 steps; --speedtest -1 crashed."""
    done = run("train.py", "--data", lab / "data", "--model", lab / "base", "--out", lab / "clock", "--schedule",
               "time", "--minutes", "0.02", "--batch", "4", "--threads", "2")
    assert done.returncode == 0, done.stderr
    record = json.loads((lab / "clock" / "run.json").read_text())
    assert record["settings"]["steps"] > 60 and record["stop"].startswith("time limit")
    for bad in (["--speedtest", "-1"], ["--steps", "0"]):  # --steps 0: Gemini review, round 3
        refused = run("train.py", "--data", lab / "data", "--model", lab / "base", *bad)
        assert refused.returncode != 0 and bad[0] in refused.stderr, bad


def test_evaluate_writes_answers_and_scores(lab):
    done = run("evaluate.py", "--model", lab / "base", "--tests", lab / "data" / "test_same.jsonl", "--out",
               lab / "results", "--batch", "2", "--threads", "2")
    assert done.returncode == 0, done.stderr
    summary = json.loads((lab / "results" / "summary.json").read_text())
    assert summary["test_same"]["rows"] == 4
    assert len(JsonlFile(lab / "results" / "predictions_test_same.jsonl").rows()) == 4
