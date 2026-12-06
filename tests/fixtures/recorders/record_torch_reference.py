"""Record what PyTorch computes, so the NumPy engine that replaced it can be checked against it.

Run once, from commit d89a944 (the last version of smalljson that used PyTorch), with PyTorch installed:

    python tests/fixtures/recorders/record_torch_reference.py tests/fixtures/torch_reference

For the tiny model (tests/fixtures/tiny_llama) as dense, loop and moe, on one fixed batch:
    - the answer loss and the balance loss,
    - every weight's gradient (before clipping) and the gradients' overall length,
    - every weight after two training steps (clipping, then AdamW). Two, because AdamW's first step barely
      depends on the size of the gradient, and the second step checks AdamW's running averages.
And how PyTorch rounds 2,000 random 32-bit numbers (every kind: tiny, huge, infinite, NaN) to bfloat16.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

from smalljson.checkpoint import Checkpoint
from smalljson.kinds import Dense, GatedPass, Looped, MixtureOfExperts
from smalljson.training import NOT_SCORED, Trainer, TrainingSettings
from smalljson.weights import SafetensorsFile

TINY = Path(__file__).resolve().parent.parent / "tiny_llama"
LR, BALANCE, GATE = 0.01, 0.01, 0.5  # a big learning rate, so that two steps change the weights visibly


def fixed_batch():
    """3 rows of 12 tokens: the first 5 are prompt (not scored), rows 2 and 3 end in padding (token 2)."""
    ids = torch.randint(3, 96, (3, 12), generator=torch.Generator().manual_seed(7))
    real = torch.ones(3, 12, dtype=torch.bool)
    real[1, 9:] = False
    real[2, 7:] = False
    ids[~real] = 2
    labels = ids.clone()
    labels[:, :5] = NOT_SCORED
    labels[~real] = NOT_SCORED
    return ids, labels, real


def model_of(kind):
    model, _ = Checkpoint(TINY).load()
    kind.convert(model, seed=0)  # the MoE routers start random: their start weights are saved below
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, GatedPass):
                module.gate.fill_(GATE)  # at 0 the extra passes would change nothing, so nothing could be checked
    return model


def weights_of(model):
    """Every weight once (the tied output layer is the embedding table)."""
    return {name: tensor.detach().clone().float() for name, tensor in model.state_dict().items()
            if not (model.config.tie_word_embeddings and name == "lm_head.weight")}


def record(kind, out, batch):
    model = model_of(kind)
    start = weights_of(model)
    trainer = Trainer(model, kind, None, TrainingSettings(lr=LR, warmup=1, balance_weight=BALANCE))
    model.train()
    answer, extra = trainer.losses(*batch)
    (answer + BALANCE * extra).backward()
    grads = {name: weight.grad.detach().clone() for name, weight in model.named_parameters()}
    length = torch.sqrt(sum(grad.pow(2).sum() for grad in grads.values()))
    for weight in model.parameters():
        weight.grad = None
    step_losses = [trainer.train_step(*batch, lr=LR) for _ in range(2)]
    if kind.name != "dense":  # the dense start weights are the tiny model itself
        SafetensorsFile(out / f"{kind.name}_start.safetensors").write(start)
    SafetensorsFile(out / f"{kind.name}_grads.safetensors").write(grads)
    SafetensorsFile(out / f"{kind.name}_after_2_steps.safetensors").write(weights_of(model))
    return {"settings": kind.to_dict(), "answer_loss": answer.item(), "balance_loss": extra.item(),
            "gradient_length": length.item(), "step_losses": step_losses}


def bfloat16_cases():
    bits = torch.randint(0, 2**32, (2000,), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    special = [0x00000000, 0x80000000, 0x3F800000, 0x3F808000, 0x3F818000, 0x7F7FFFFF, 0x7F800000, 0xFF800000,
               0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0x00000001, 0x00800000, 0x007FFFFF, 0x3F80FFFF, 0x477FE000]
    bits = torch.cat((torch.tensor(special, dtype=torch.int64), bits))
    floats = (bits - (bits >= 2**31).long() * 2**32).to(torch.int32).view(torch.float32)
    rounded = floats.to(torch.bfloat16).view(torch.int16).long() & 0xFFFF
    return {"float32_bits": bits.tolist(), "bfloat16_bits": rounded.tolist()}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    batch = fixed_batch()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            check=False).stdout.strip()
    reference = {"source": f"PyTorch {torch.__version__}, smalljson at {commit}", "learning_rate": LR,
                 "balance_weight": BALANCE, "gate": GATE, "clip": 1.0, "betas": [0.9, 0.95], "eps": 1e-8,
                 "batch": {"ids": batch[0].tolist(), "labels": batch[1].tolist(), "real": batch[2].tolist()},
                 "kinds": {kind.name: record(kind, out, batch) for kind in (Dense(), Looped(), MixtureOfExperts())},
                 "bfloat16": bfloat16_cases()}
    (out / "reference.json").write_text(json.dumps(reference) + "\n", encoding="utf-8")
    for name, values in reference["kinds"].items():
        print(name, {key: value for key, value in values.items() if key != "settings"})


if __name__ == "__main__":
    main()
