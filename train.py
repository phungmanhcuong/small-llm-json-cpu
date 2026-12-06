#!/usr/bin/env python3
"""Fine-tune the small model on train.jsonl, on the CPU, and stop before the time limit.

    python3 train.py --data data --out model --steps 60 --minutes 9.5
    python3 train.py --arch moe --schedule time --minutes 8.5 --out model_moe
    python3 train.py --data data --speedtest 6       # time a few steps, save nothing

Only the answer (the JSON) is scored, not the prompt (see smalljson/training.py). --model can also be a model
folder of a kind (loop or moe): training then continues it, and --arch must name the same kind.
"""
import argparse
import json
import time
from pathlib import Path

import smalljson
from smalljson.checkpoint import Checkpoint, count_weights
from smalljson.data import JsonlFile
from smalljson.hub import BASE_MODEL, model_folder
from smalljson.kinds import KINDS, ModelKind
from smalljson.training import Trainer, TrainingSettings


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--data", default="data")
    cli.add_argument("--extra", nargs="*", default=[], help="more training files, e.g. gemini/gemini_train.jsonl")
    cli.add_argument("--out", default="model")
    cli.add_argument("--model", default=BASE_MODEL, help=f"the model to start from: a folder, or {BASE_MODEL}")
    cli.add_argument("--arch", choices=list(KINDS), default="dense", help="dense, loop or moe (smalljson/kinds.py)")
    cli.add_argument("--loops", type=int, default=2, help="loop: how many times the top layers run")
    cli.add_argument("--loop-start", type=int, default=None, help="loop: first layer that runs again (default: top half)")
    cli.add_argument("--experts", type=int, default=4, help="moe: experts per MoE layer")
    cli.add_argument("--topk", type=int, default=2, help="moe: experts used per token")
    cli.add_argument("--moe-every", type=int, default=2, help="moe: every Nth layer gets experts")
    cli.add_argument("--balance", type=float, default=0.01, help="moe: weight of the load-balancing loss")
    cli.add_argument("--steps", type=int, default=60, help="planned optimizer steps (sets the schedule)")
    cli.add_argument("--minutes", type=float, default=9.5, help="hard limit for the training loop")
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--lr", type=float, default=2e-4)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--schedule", choices=("steps", "time"), default="steps",
                     help="steps: the rate falls to 10%% by the last planned step; time: it falls to 10%% at "
                          "--minutes, and training runs until then (--steps is only an upper bound)")
    cli.add_argument("--train-layers", type=int, default=0, help="train only the top N layers (0 = all)")
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--speedtest", type=int, default=0, help="time this many steps, then stop; saves nothing")
    options = cli.parse_args()
    if options.train_layers and options.arch != "dense":
        cli.error("--train-layers works with --arch dense only")

    smalljson.use_threads(options.threads)
    loaded = time.monotonic()
    base = Checkpoint(model_folder(options.model))
    model, kind = base.load()
    tokenizer = base.tokenizer()
    if kind.name == "dense":  # start a new kind from the dense model
        settings = {"loop": {"loops": options.loops, "start": options.loop_start},
                    "moe": {"experts": options.experts, "topk": options.topk, "every": options.moe_every}}
        kind = ModelKind.from_dict({"arch": options.arch, **settings.get(options.arch, {})})
        kind.convert(model, options.seed)
    elif kind.name != options.arch:
        cli.error(f"{options.model} is already a {kind.name} model: give --arch {kind.name} to train it further")
    trainer = Trainer(model, kind, tokenizer, TrainingSettings(
        steps=options.steps, minutes=options.minutes, batch=options.batch, lr=options.lr, warmup=options.warmup,
        schedule=options.schedule, balance=options.balance, train_layers=options.train_layers, seed=options.seed))
    print(f"model {options.model} as {options.arch}: {count_weights(model):,} weights, training "
          f"{sum(w.numel() for w in trainer.weights):,} (top {options.train_layers or 'all'} layers), "
          f"{options.threads} threads; loaded in {time.monotonic() - loaded:.1f} s", flush=True)

    examples = JsonlFile(Path(options.data) / "train.jsonl").examples()
    for extra in options.extra:
        examples += JsonlFile(extra).examples()
    run = trainer.train(examples, options.speedtest)
    if options.speedtest:
        timed = [row["seconds"] for row in run["log"][1:]] or [run["log"][0]["seconds"]]
        print(f"SPEED {sum(timed) / len(timed):.2f} s per step of {options.batch} examples "
              f"(mean of {len(timed)} steps after the first)", flush=True)
        return
    out = Path(options.out)
    Checkpoint(out).save(model, kind, base.folder / "tokenizer.json")
    run = {"model": options.model, **run, "settings": vars(options)}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"DONE {run['steps_done']} steps, {run['examples_seen']} examples in {run['training_seconds'] / 60:.2f} "
          f"min ({run['stop']}); saved to {out}", flush=True)


if __name__ == "__main__":
    main()
