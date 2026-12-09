"""The command-line scripts, end to end, on a tiny random model that uses the real tokenizer (no download)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import smalljson
from smalljson.parts.kinds import Dense
from smalljson.parts.layers import manual_seed
from smalljson.parts.model import LanguageModel, ModelConfig
from smalljson.support.checkpoint import Checkpoint
from smalljson.support.data import DatasetBuilder, JsonlFile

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


def test_train_a_dynamic_convolution_model(lab):
    """The dynconv kind trains through train.py: its settings are recorded and saved, and training moves the mixing
    weights away from 0 (where they start)."""
    done = run("train.py", "--data", lab / "data", "--model", lab / "base", "--out", lab / "dynconv",
               "--arch", "dynconv", "--conv-where", "all", "--conv-rank", "4", "--steps", "2", "--batch", "4",
               "--threads", "2")
    assert done.returncode == 0, done.stderr
    run_record = json.loads((lab / "dynconv" / "run.json").read_text())
    assert run_record["arch"] == {"arch": "dynconv", "where": "all", "rank": 4, "width": 4, "dynamic": True}
    assert run_record["steps_done"] == 2
    model, kind = Checkpoint(lab / "dynconv").load()
    assert kind.name == "dynconv"
    mixes = [weight for name, weight in model.named_parameters() if name.endswith("conv_mix")]
    assert len(mixes) == 2 * 7 and any(abs(weight.data).max() > 0 for weight in mixes)


def test_a_new_model_from_scratch_trains(lab):
    """new_model.py makes a folder with random starting weights (spread 0.02, norms at 1) and SmolLM2's tokenizer;
    train.py then trains it like any model folder."""
    made = run("new_model.py", "--size", "tiny", "--out", lab / "scratch", "--seed", "3", "--threads", "2")
    assert made.returncode == 0, made.stderr
    model, kind = Checkpoint(lab / "scratch").load()
    assert kind.name == "dense" and model.config.num_hidden_layers == 4 and model.config.hidden_size == 96
    table = model.model.embed_tokens.weight.data
    assert 0.015 < table.std() < 0.025
    assert all((weight.data == 1).all() for name, weight in model.named_parameters() if name.endswith("norm.weight"))
    done = run("train.py", "--data", lab / "data", "--model", lab / "scratch", "--out", lab / "scratch_trained",
               "--lr", "1e-3", "--steps", "2", "--batch", "4", "--threads", "2")
    assert done.returncode == 0, done.stderr
    losses = [step["loss"] for step in json.loads((lab / "scratch_trained" / "run.json").read_text())["log"]]
    assert len(losses) == 2 and all(0 < loss < 20 for loss in losses)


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


def test_evaluate_refuses_bad_options(lab):
    """Gemini review of the NumPy version, round 1: --batch 0 crashed only after the model had loaded, --limit -1
    tested every row but the last, and two test files with the same name saved their answers over each other."""
    test = lab / "data" / "test_same.jsonl"
    for bad in (["--tests", test, "--batch", "0"], ["--tests", test, "--limit", "-1"],
                ["--tests", test, lab / "copy" / "test_same.jsonl"]):
        refused = run("evaluate.py", "--model", lab / "base", "--threads", "2", *bad)
        assert refused.returncode != 0 and "--batch must be at least 1" in refused.stderr, bad


def test_a_trial_or_before_run_keeps_the_full_results(lab):
    """Gemini review of the NumPy version, round 1: a trial run (--limit) wrote its summary over the model
    folder's full summary.json, and a --before run wrote the untrained answers over the trained model's ones."""
    folder = lab / "trial"
    shutil.copytree(lab / "base", folder)
    test = lab / "data" / "test_same.jsonl"
    assert run("evaluate.py", "--model", folder, "--tests", test, "--threads", "2").returncode == 0
    full = {name: (folder / name).read_bytes() for name in ("summary.json", "predictions_test_same.jsonl")}
    assert run("evaluate.py", "--model", folder, "--tests", test, "--limit", "2", "--threads", "2").returncode == 0
    before = subprocess.run([sys.executable, ROOT / "evaluate.py", "--model", folder, "--tests", test, "--before",
                             "--threads", "2"], capture_output=True, text=True, cwd=lab, check=False)  # in lab/
    assert before.returncode == 0, before.stderr
    assert {name: (folder / name).read_bytes() for name in full} == full
    assert (folder / "summary_first2.json").exists() and (lab / "results_before" / "summary_before.json").exists()


def test_threads_must_be_at_least_1():
    """Gemini review of the NumPy version, round 1: --threads 0 went through to the thread settings."""
    with pytest.raises(SystemExit):
        smalljson.threads_option(["--threads", "0"])
    assert smalljson.threads_option(["--data", "x", "--threads", "3"]) == 3


def test_train_refuses_impossible_numbers(lab):
    """Gemini review of the NumPy version, round 3: --minutes nan, a negative --lr, --warmup or --balance were
    accepted."""
    for bad in (["--minutes", "nan"], ["--lr=-2e-4"], ["--warmup", "-1"], ["--balance", "-0.01"]):  # -2e-4 alone
        # would be read as an option name, not a number
        refused = run("train.py", "--data", lab / "data", "--model", lab / "base", "--threads", "2", *bad)
        assert refused.returncode != 0 and "--lr must be above 0" in refused.stderr, bad


def test_the_downloaded_model_tested_with_and_without_before_keeps_both():
    """Gemini review of the NumPy version, round 3: --before and a plain run of the downloaded model both wrote
    into results_before, so the second replaced the first's answers."""
    import evaluate
    assert evaluate.output_folder("HuggingFaceTB/SmolLM2-135M-Instruct", before=True) == Path("results_before")
    assert evaluate.output_folder("HuggingFaceTB/SmolLM2-135M-Instruct", before=False) == Path("results_base")
    assert evaluate.output_folder(ROOT, before=False) == ROOT  # a model folder keeps its own answers
    assert evaluate.output_folder(ROOT, before=True, out="mine") == Path("mine")


def test_importing_smalljson_does_not_import_numpy():
    """The scripts set the number of threads after importing smalljson and before NumPy loads, so smalljson's
    __init__.py must never import NumPy (Gemini review of the NumPy version, round 4)."""
    check = subprocess.run([sys.executable, "-c", "import sys, smalljson; print('numpy' in sys.modules)"],
                           capture_output=True, text=True, cwd=ROOT, check=False)
    assert check.stdout.strip() == "False", check.stderr


def test_evaluate_refuses_test_files_named_like_the_summary_keys(lab):
    """Gemini review of the NumPy version, round 5: a test file called model.jsonl or before.jsonl wrote its
    scores over the summary's own "model" or "before" entry."""
    for name in ("model.jsonl", "before.jsonl"):
        refused = run("evaluate.py", "--model", lab / "base", "--threads", "2", "--tests", lab / name)
        assert refused.returncode != 0 and "other than model and before" in refused.stderr, name
