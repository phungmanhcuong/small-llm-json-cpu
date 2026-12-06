#!/usr/bin/env python3
"""Fine-tune the small model on train.jsonl, on the CPU, and stop before the time limit.

    python3 train.py --data data --out model --steps 60 --minutes 9.5
    python3 train.py --data data --speedtest 6       # time a few steps, save nothing

Only the answer (the JSON) is scored, not the prompt: the model learns to write answers,
not to repeat requests. The clock starts at the first training step and the loop stops
before a step would end past --minutes.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from architectures import DEFAULTS, balance_loss, describe, mark_real_tokens, save_model, transform
from common import END, MODEL, PROMPT, answer_text, read


def batches(rows, size, rng):
    order = list(range(len(rows)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order) - size + 1, size):
            yield [rows[i] for i in order[start:start + size]]


def encode(tokenizer, batch):
    """Token ids of prompt + answer, and labels that score the answer only (-100 = not scored)."""
    sequences, labels = [], []
    for row in batch:
        prompt = tokenizer(PROMPT.format(message=row["message"]), add_special_tokens=False)["input_ids"]
        answer = tokenizer(answer_text(row["answer"]) + END, add_special_tokens=False)["input_ids"]
        sequences.append(prompt + answer)
        labels.append([-100] * len(prompt) + answer)
    width = max(len(s) for s in sequences)
    ids = torch.full((len(batch), width), tokenizer.pad_token_id)
    target = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (sequence, label) in enumerate(zip(sequences, labels)):
        ids[i, :len(sequence)] = torch.tensor(sequence)
        target[i, :len(label)] = torch.tensor(label)
        mask[i, :len(sequence)] = 1
    return ids, target, mask


def answer_loss(model, ids, target, mask):
    """Cross-entropy on the answer tokens. The output layer runs only where a token is scored."""
    mark_real_tokens(model, mask)  # MoE blocks skip the padding
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state  # no generation cache
    mark_real_tokens(model, None)
    hidden, target = hidden[:, :-1], target[:, 1:]  # position t predicts token t + 1
    scored = target != -100
    return F.cross_entropy(model.lm_head(hidden[scored]), target[scored])


def lr_scale(step, planned, warmup):
    """Share of the full learning rate at this step: warm up to 1, then fall in a straight line to 0.1."""
    warm = max(1, warmup)
    if step < warm:
        return (step + 1) / warm
    return 1 - 0.9 * (step - warm + 1) / max(1, planned - warm)


def lr_scale_time(step, elapsed, limit, warmup):
    """Like lr_scale, but the fall follows the clock: full rate after warm-up, 10% when the time limit is reached.
    Use it to give several kinds of model the same training time without guessing their speed."""
    warm = max(1, warmup)
    if step < warm:
        return (step + 1) / warm
    return max(0.1, 1 - 0.9 * elapsed / limit)


def choose_trainable(model, layers):
    """Train only the top `layers` transformer blocks (0 = every weight)."""
    blocks = model.model.layers
    if layers <= 0 or layers >= len(blocks):
        return [p for p in model.parameters() if p.requires_grad]
    for parameter in model.parameters():
        parameter.requires_grad = False
    for block in list(blocks)[-layers:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in model.model.norm.parameters():
        parameter.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--data", default="data")
    cli.add_argument("--extra", nargs="*", default=[], help="more training files to mix in, e.g. gemini/gemini_train.jsonl")
    cli.add_argument("--out", default="model")
    cli.add_argument("--model", default=MODEL)
    cli.add_argument("--arch", choices=list(DEFAULTS), default="dense", help="dense, loop or moe (see architectures.py)")
    cli.add_argument("--loops", type=int, default=2, help="loop: how many times the top layers run")
    cli.add_argument("--loop-start", type=int, default=None, help="loop: first layer that runs again (default: the top half)")
    cli.add_argument("--experts", type=int, default=4, help="moe: experts per MoE block")
    cli.add_argument("--topk", type=int, default=2, help="moe: experts used per token")
    cli.add_argument("--moe-every", type=int, default=2, help="moe: every Nth layer gets experts")
    cli.add_argument("--balance", type=float, default=0.01, help="moe: weight of the load-balancing loss")
    cli.add_argument("--steps", type=int, default=60, help="planned optimizer steps (sets the schedule)")
    cli.add_argument("--minutes", type=float, default=9.5, help="hard limit for the training loop")
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--lr", type=float, default=2e-4)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--schedule", choices=("steps", "time"), default="steps",
                     help="steps: the rate falls to 10%% by the last planned step; time: it falls to 10%% at --minutes, "
                          "and training runs until then (--steps is only an upper bound)")
    cli.add_argument("--train-layers", type=int, default=0, help="train only the top N blocks (0 = all)")
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--speedtest", type=int, default=0, help="time this many steps, then stop; saves nothing")
    options = cli.parse_args()

    torch.manual_seed(options.seed)
    torch.set_num_threads(options.threads)
    rng = random.Random(options.seed)
    loaded = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(options.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = END
    model = AutoModelForCausalLM.from_pretrained(options.model, dtype=torch.float32)
    arch = {"arch": options.arch}
    if options.arch == "loop":
        start = options.loop_start if options.loop_start is not None else len(model.model.layers) // 2
        arch.update(loops=options.loops, start=start)
    if options.arch == "moe":
        arch.update(experts=options.experts, topk=options.topk, every=options.moe_every)
    if options.train_layers and options.arch != "dense":
        cli.error("--train-layers works with --arch dense only")
    transform(model, arch)
    model.train()
    trainable = choose_trainable(model, options.train_layers)
    print(f"model {options.model} as {options.arch}: {describe(model)}, training {sum(p.numel() for p in trainable):,} "
          f"(top {options.train_layers or 'all'} blocks), {options.threads} threads; "
          f"loaded in {time.monotonic() - loaded:.1f} s", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=options.lr, betas=(0.9, 0.95), weight_decay=0.0)

    rows = read(Path(options.data) / "train.jsonl")
    for extra in options.extra:
        rows += read(extra)
    stream = batches(rows, options.batch, rng)
    planned = options.speedtest or options.steps
    limit = options.minutes * 60
    log, started, step_seconds = [], time.monotonic(), 0.0
    stop = "planned steps done"
    for step in range(planned):
        elapsed = time.monotonic() - started
        if not options.speedtest and elapsed + step_seconds > limit:
            stop = f"time limit: the next step would end after {options.minutes} minutes"
            break
        if options.schedule == "time" and not options.speedtest:
            scale = lr_scale_time(step, elapsed, limit, options.warmup)
        else:
            scale = lr_scale(step, planned, options.warmup)
        for group in optimizer.param_groups:
            group["lr"] = options.lr * scale
        begin = time.monotonic()
        ids, target, mask = encode(tokenizer, next(stream))
        answer = answer_loss(model, ids, target, mask)
        loss = answer + options.balance * balance_loss(model) if options.arch == "moe" else answer
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step_seconds = time.monotonic() - begin
        # "loss" is the answer loss only, so it can be compared across dense, loop and moe.
        log.append({"step": step + 1, "loss": round(answer.item(), 4), "seconds": round(step_seconds, 2),
                    "tokens": int(mask.sum()), "lr": options.lr * scale})
        print(f"step {step + 1:4d}  loss {answer.item():.4f}  {step_seconds:5.2f} s  "
              f"elapsed {time.monotonic() - started:6.1f} s", flush=True)
    wall = time.monotonic() - started

    if options.speedtest:
        timed = [row["seconds"] for row in log[1:]] or [log[0]["seconds"]]
        print(f"SPEED {sum(timed) / len(timed):.2f} s per step of {options.batch} examples "
              f"(mean of {len(timed)} steps after the first)", flush=True)
        return
    out = Path(options.out)
    save_model(model, tokenizer, out, arch)
    run = {"model": options.model, "arch": arch, "weights": describe(model), "steps_done": len(log), "steps_planned": options.steps, "stop": stop,
           "training_seconds": round(wall, 1), "examples_seen": len(log) * options.batch,
           "train_rows": len(rows), "settings": vars(options), "log": log}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"DONE {len(log)} steps, {len(log) * options.batch} examples in {wall / 60:.2f} min ({stop}); "
          f"saved to {out}", flush=True)


if __name__ == "__main__":
    main()
