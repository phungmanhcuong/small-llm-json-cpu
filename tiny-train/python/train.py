#!/usr/bin/env python3
"""Train a model on train.jsonl, on the CPU, and stop before the time limit.

    python3 tiny-train/python/train.py --model base_tiny --data data_big --extra gemini/gemini_train.jsonl \
        --out tiny_dense --lr 0.001 --warmup 100 --batch 32 --steps 3000 --minutes 600   # the tiny model, from scratch
    python3 tiny-train/python/train.py --model base_tiny --data data_big --batch 32 --speedtest 6
                                                     # time a few steps, save nothing

Only the answer (the JSON) is scored, not the prompt (see smalljson/core/training.py). --model is a model folder: a
new one from new_model.py, or a trained one, which training then continues.
"""
import argparse
import json
import math
import time
from pathlib import Path

import smalljson

if __name__ == "__main__":  # first, before NumPy is imported: it reads the number of threads only then
    smalljson.use_threads(smalljson.threads_option())

# These imports load NumPy, so they must stay below the line above.
from smalljson.core.training import fine_tune
from smalljson.parts.training import TrainingSettings
from smalljson.support.checkpoint import Checkpoint
from smalljson.support.data import JsonlFile


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--data", default="data")
    cli.add_argument("--extra", nargs="*", default=[], help="more training files, e.g. gemini/gemini_train.jsonl")
    cli.add_argument("--out", default="model")
    cli.add_argument("--model", required=True, help="the model to start from: a folder (new_model.py makes one)")
    cli.add_argument("--steps", type=int, default=None,
                     help="planned optimizer steps for --schedule steps (default 60); with --schedule time only an "
                          "upper limit (default: none)")
    cli.add_argument("--minutes", type=float, default=9.5, help="hard limit for the training loop")
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--lr", type=float, default=2e-4)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--schedule", choices=("steps", "time"), default="steps",
                     help="steps: the rate falls to 10%% by the last planned step; time: it falls to 10%% at "
                          "--minutes, and training runs until then (--steps is only an upper bound)")
    cli.add_argument("--threads", type=int, default=smalljson.DEFAULT_THREADS, help="CPU cores for the matrix "
                     "math. The script's first lines already used it, before NumPy loads (see smalljson.use_threads)")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--speedtest", type=int, default=0, help="time this many steps, then stop; saves nothing")
    options = cli.parse_args()
    # TrainingSettings.check refuses these too; checking here as well stops a bad command before the model load.
    finite = all(math.isfinite(number) for number in (options.minutes, options.lr))
    if not finite or options.minutes <= 0 or options.lr <= 0 or options.batch < 1 or options.speedtest < 0 or \
            options.warmup < 0 or (options.steps is not None and options.steps < 1):
        cli.error("--minutes (a real number) and --lr must be above 0, --batch and --steps at least 1, and "
                  "--speedtest and --warmup 0 or more")
    if options.steps is None:  # TrainingSettings decides: 60 steps for "steps", no limit for "time"
        options.steps = TrainingSettings(schedule=options.schedule).planned_steps()

    loaded = time.monotonic()
    base = Checkpoint(options.model)
    model, kind = base.load()
    tokenizer = base.tokenizer()
    settings = TrainingSettings(
        steps=options.steps, minutes=options.minutes, batch=options.batch, lr=options.lr, warmup=options.warmup,
        schedule=options.schedule, seed=options.seed)
    settings.check(options.speedtest)
    training = model.weights_to_train()
    print(f"model {options.model} as {kind.name}: {model.count_weights():,} weights, training "
          f"{sum(w.data.size for w in training):,} (all), "
          f"{options.threads} threads; loaded in {time.monotonic() - loaded:.1f} s", flush=True)

    examples = JsonlFile(Path(options.data) / "train.jsonl").examples()
    for extra in options.extra:
        examples += JsonlFile(extra).examples()
    run = fine_tune(model, kind, tokenizer, examples, settings, options.speedtest)
    if options.speedtest:
        timed = [row["seconds"] for row in run["log"][1:]] or [run["log"][0]["seconds"]]
        which = f"mean of {len(timed)} steps after the first" if len(run["log"]) > 1 else \
            "the first step only, which also includes one-time setup"
        print(f"SPEED {sum(timed) / len(timed):.2f} s per step of {options.batch} examples ({which})", flush=True)
        return
    out = Path(options.out)
    Checkpoint(out).save(model, kind, base.folder / "tokenizer.json")
    # The record: the run, and the command line as in every saved run.
    run = {"model": options.model, **run, "settings": vars(options)}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"DONE {run['steps_done']} steps, {run['examples_seen']} examples in {run['training_seconds'] / 60:.2f} "
          f"min ({run['stop']}); saved to {out}", flush=True)


if __name__ == "__main__":
    main()
