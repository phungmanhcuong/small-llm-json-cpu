"""The two scripts end to end, on the real tiny model with the real tokenizer, and a check of the gradients.

The tokenizer file is the repo's (tests/fixtures/smollm2_tokenizer.json); the 16 examples are tiny-train/sample.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from smalljson.core.training import loss
from smalljson.math import no_grad
from smalljson.parts.layers import manual_seed
from smalljson.parts.model import LanguageModel, ModelConfig
from smalljson.parts.training import Batch
from smalljson.support.checkpoint import Checkpoint

HERE = Path(__file__).resolve().parent.parent  # tiny-train/python
SAMPLE = HERE.parent / "sample"
# model.safetensors of `new_model.py --size tiny --seed 0`, as the full version (commit 48fce95) writes it.
FULL_VERSION_SHA256 = "3a1a11a7f3b81ed6e4eb31c6052386d70861578f0a10f929acef62df657c5940"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=HERE, check=False)


def test_a_new_tiny_model_trains(tmp_path):
    """Random weights, then the loss falls step after step."""
    made = run("new_model.py", "--size", "tiny", "--out", tmp_path / "scratch", "--seed", "0", "--threads", "2")
    assert made.returncode == 0, made.stderr
    assert "5,124,960 weights" in made.stdout
    done = run("train.py", "--data", SAMPLE, "--model", tmp_path / "scratch", "--out", tmp_path / "trained",
               "--lr", "1e-3", "--warmup", "2", "--steps", "6", "--batch", "8", "--threads", "2")
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "trained" / "run.json").read_text())
    assert record["steps_done"] == 6 and record["weights"] == "5,124,960 weights"
    losses = [step["loss"] for step in record["log"]]
    # A new model gives every token about the same chance: the loss starts near ln(49,152) = 10.80.
    assert abs(losses[0] - math.log(49152)) < 0.15
    assert losses[-1] < losses[0] - 0.3, losses
    assert all((tmp_path / "trained" / name).exists()
               for name in ("config.json", "arch.json", "tokenizer.json", "model.safetensors"))


def test_new_model_gives_the_same_weights_as_the_full_version(tmp_path):
    """Seed 0 gives the weight file of the full version's new_model.py, byte for byte: weight tables with spread
    0.02, the norms at 1. Another seed gives other weights."""
    for seed in (0, 1):
        made = run("new_model.py", "--size", "tiny", "--out", tmp_path / f"seed{seed}", "--seed", seed, "--threads", "2")
        assert made.returncode == 0, made.stderr
    digest = hashlib.sha256((tmp_path / "seed0" / "model.safetensors").read_bytes()).hexdigest()
    assert digest == FULL_VERSION_SHA256
    assert hashlib.sha256((tmp_path / "seed1" / "model.safetensors").read_bytes()).hexdigest() != digest
    model, kind = Checkpoint(tmp_path / "seed0").load()
    assert kind.name == "dense" and model.config.num_hidden_layers == 4 and model.config.hidden_size == 96
    for name, weight in model.named_parameters():
        if weight.data.ndim == 2:
            assert abs(weight.data.mean()) < 0.002 and abs(weight.data.std() - 0.02) < 0.002, name
        else:
            assert (weight.data == 1).all(), name


def test_wrong_command_lines_are_refused(tmp_path):
    assert run("train.py", "--data", SAMPLE).returncode == 2  # no --model
    assert run("train.py", "--model", "x", "--arch", "moe").returncode == 2  # an option of the full version
    assert run("new_model.py", "--size", "small", "--out", tmp_path / "no").returncode == 2


def test_backward_gives_the_slope_of_the_loss():
    """The gradients that backward() finds, checked against the definition: move one weight a little up and down,
    and see how much the loss changes. A small model (3,000 weights), so that 32-bit numbers are exact enough."""
    manual_seed(1)
    model = LanguageModel(ModelConfig(vocab_size=40, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=4))
    batch = Batch.pad([[3, 9, 27, 1, 14, 5, 2], [8, 30, 11, 6, 2]], [3, 2], 2)
    model.train()
    weights = model.weights_to_train()
    loss(model, batch).backward()
    checked = 0
    for name, weight in model.named_parameters():
        at = np.unravel_index(np.abs(weight.grad).argmax(), weight.grad.shape)  # the weight with the steepest slope
        kept, nudge = weight.data[at], np.float32(0.01)
        with no_grad():
            weight.data[at] = kept + nudge
            up = loss(model, batch).item()
            weight.data[at] = kept - nudge
            down = loss(model, batch).item()
            weight.data[at] = kept
        slope = (up - down) / (2 * float(nudge))
        assert abs(slope - weight.grad[at]) < 0.002 + 0.03 * abs(slope), name
        checked += 1
    assert checked == len(weights) == 2 * 9 + 2  # 9 tables per layer, the token table (tied), the final norm
