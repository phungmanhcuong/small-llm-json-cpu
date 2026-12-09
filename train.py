#!/usr/bin/env python3
"""Fine-tune the small model on train.jsonl, on the CPU, and stop before the time limit.

    python3 train.py --data data --out model --steps 60 --minutes 9.5
    python3 train.py --arch moe --schedule time --minutes 8.5 --out model_moe   # trains until the time is up
    python3 train.py --data data --speedtest 6       # time a few steps, save nothing

Only the answer (the JSON) is scored, not the prompt (see smalljson/training.py). --model can also be a model
folder of a kind (loop or moe): training then continues it, --arch must name the same kind, and the folder's own
settings (loops, experts, ...) are kept whatever the options say; the run prints and records them.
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
from smalljson.parts.kinds import KINDS, ModelKind
from smalljson.parts.training import TrainingSettings
from smalljson.support.checkpoint import Checkpoint
from smalljson.support.data import JsonlFile
from smalljson.support.hub import BASE_MODEL, model_folder

# The command-line option that holds each setting of a kind ("start" is --loop-start), for the run record.
OPTION_NAMES = {"loops": "loops", "start": "loop_start", "experts": "experts", "topk": "topk", "every": "moe_every",
                "where": "conv_where", "rank": "conv_rank", "width": "conv_width", "dynamic": "conv_dynamic"}


def model_and_kind(options, cli):
    """Loads the starting model. A dense model becomes the kind that --arch names. A model folder that already
    is a loop or moe model keeps its own kind and settings, whatever the options say."""
    base = Checkpoint(model_folder(options.model))
    model, kind = base.load()
    if kind.name == "dense":  # start a new kind from the dense model
        settings = {"loop": {"loops": options.loops, "start": options.loop_start},
                    "moe": {"experts": options.experts, "topk": options.topk, "every": options.moe_every},
                    "dynconv": {"where": options.conv_where, "rank": options.conv_rank, "width": options.conv_width,
                                "dynamic": not options.conv_static}}
        kind = ModelKind.from_dict({"arch": options.arch, **settings.get(options.arch, {})})
        kind.convert(model, options.seed)
    elif kind.name != options.arch:
        cli.error(f"{options.model} is already a {kind.name} model: give --arch {kind.name} to train it further")
    else:
        print(f"continuing the {kind.name} model with its own settings {kind.settings()}", flush=True)
    return base, model, kind


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--data", default="data")
    cli.add_argument("--extra", nargs="*", default=[], help="more training files, e.g. gemini/gemini_train.jsonl")
    cli.add_argument("--out", default="model")
    cli.add_argument("--model", default=BASE_MODEL, help=f"the model to start from: a folder, or {BASE_MODEL}")
    cli.add_argument("--arch", choices=list(KINDS), default="dense",
                     help="dense, loop, moe or dynconv (smalljson/parts/kinds/)")
    cli.add_argument("--loops", type=int, default=2, help="loop: how many times the top layers run")
    cli.add_argument("--loop-start", type=int, default=None, help="loop: first layer that runs again (default: top half)")
    cli.add_argument("--experts", type=int, default=4, help="moe: experts per MoE layer")
    cli.add_argument("--topk", type=int, default=2, help="moe: experts used per token")
    cli.add_argument("--moe-every", type=int, default=2, help="moe: every Nth layer gets experts")
    cli.add_argument("--balance", type=float, default=0.01, help="moe: weight of the load-balancing loss")
    cli.add_argument("--conv-where", choices=("qkv", "all"), default="qkv",
                     help="dynconv: after the query/key/value layers, or after every linear layer")
    cli.add_argument("--conv-rank", type=int, default=16, help="dynconv: numbers per token that make its weights")
    cli.add_argument("--conv-width", type=int, default=4, help="dynconv: tokens mixed (itself and the ones before)")
    cli.add_argument("--conv-static", action="store_true",
                     help="dynconv: one set of mixing weights for every token (the paper's static baseline)")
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
    cli.add_argument("--train-layers", type=int, default=0, help="train only the top N layers (0 = all)")
    cli.add_argument("--threads", type=int, default=smalljson.DEFAULT_THREADS, help="CPU cores for the matrix "
                     "math. The script's first lines already used it, before NumPy loads (see smalljson.use_threads)")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--speedtest", type=int, default=0, help="time this many steps, then stop; saves nothing")
    options = cli.parse_args()
    # TrainingSettings.check refuses these too; checking here as well stops a bad command before the slow model load.
    if options.train_layers and options.arch != "dense":
        cli.error("--train-layers works with --arch dense only")
    finite = all(math.isfinite(number) for number in (options.minutes, options.lr, options.balance))
    if not finite or options.minutes <= 0 or options.lr <= 0 or options.batch < 1 or options.speedtest < 0 or \
            options.warmup < 0 or options.balance < 0 or (options.steps is not None and options.steps < 1):
        cli.error("--minutes (a real number) and --lr must be above 0, --batch and --steps at least 1, and "
                  "--speedtest, --warmup and --balance 0 or more")
    if options.steps is None:  # TrainingSettings decides: 60 steps for "steps", no limit for "time"
        options.steps = TrainingSettings(schedule=options.schedule).planned_steps()

    loaded = time.monotonic()
    base, model, kind = model_and_kind(options, cli)
    tokenizer = base.tokenizer()
    settings = TrainingSettings(
        steps=options.steps, minutes=options.minutes, batch=options.batch, lr=options.lr, warmup=options.warmup,
        schedule=options.schedule, balance_weight=options.balance, train_layers=options.train_layers, seed=options.seed)
    settings.check(kind, options.speedtest)
    training = model.weights_to_train(options.train_layers)
    trained = f"top {options.train_layers} layers; the embeddings stay frozen" if options.train_layers else "all"
    print(f"model {options.model} as {options.arch}: {model.count_weights():,} weights, training "
          f"{sum(w.data.size for w in training):,} ({trained}), "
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
    # The record: the command line, as in every saved run, with the kind's own settings written over it, so a
    # continued loop or moe model shows the settings it really has.
    settings = {**vars(options), **{OPTION_NAMES[key]: value for key, value in kind.settings().items()}}
    run = {"model": options.model, **run, "settings": settings}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"DONE {run['steps_done']} steps, {run['examples_seen']} examples in {run['training_seconds'] / 60:.2f} "
          f"min ({run['stop']}); saved to {out}", flush=True)


if __name__ == "__main__":
    main()
