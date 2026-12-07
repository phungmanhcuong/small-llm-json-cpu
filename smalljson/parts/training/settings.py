"""Fine-tuning on a CPU within a time limit.

    TrainingSettings  every number that steers a run
    StepSchedule      the learning rate: warm up, then fall to 10% by the last planned step
    TimeSchedule      the same, but the fall follows the clock: 10% at the time limit
    Batcher           shuffled batches of examples as token numbers, with labels that score only the answer
    Trainer           runs the steps, stops before the time limit, and keeps a log of every step
"""
import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np

from smalljson.parts.data.prompt import PromptFormat
from smalljson.parts.layers import functions as F
from smalljson.parts.training import AdamW, clip_grad_norm
from smalljson.support.checkpoint import count_weights

NOT_SCORED = -100  # the label of a token the loss ignores (the prompt and the padding)


@dataclass
class TrainingSettings:
    steps: int = None  # planned optimizer steps; None means 60 for schedule "steps" and no limit for "time"
    minutes: float = 9.5  # hard limit for the training loop
    batch: int = 8  # examples per step
    lr: float = 2e-4  # peak learning rate
    warmup: int = 5  # steps to reach the peak
    schedule: str = "steps"  # "steps" (StepSchedule) or "time" (TimeSchedule)
    balance_weight: float = 0.01  # MoE only: how much the load-balancing loss counts
    train_layers: int = 0  # dense only: train only the top N layers (0 = all)
    seed: int = 0

    def planned_steps(self):
        if self.steps is not None:
            return self.steps
        return 60 if self.schedule == "steps" else 1_000_000  # the clock schedule ends at the time limit


class StepSchedule:
    """Share of the full learning rate at each step: warm up to 1, then fall in a straight line to 0.1.
    Both schedules take (step, elapsed seconds), so the trainer can call either one the same way; this one
    ignores the seconds. Steps count from 0 here; the run record counts them from 1.

    With 60 planned steps and 5 of warm-up: step 0 gives 0.2, step 4 gives 1.0 (the peak), step 5 gives 0.984
    (the fall starts at once), and step 59, the last, gives 0.1."""

    def __init__(self, planned, warmup):
        self.planned, self.warm = planned, max(1, warmup)  # with no warm-up (0), step 0 gives (0 + 1) / 1 = 1.0

    def scale(self, step, elapsed):
        if step < self.warm:
            return (step + 1) / self.warm
        return max(0.1, 1 - 0.9 * (step - self.warm + 1) / max(1, self.planned - self.warm))


class TimeSchedule:
    """Like StepSchedule, but the fall follows the clock: the rate falls with the time since training started and
    reaches 10% at the time limit. Right after warm-up it is a little below the peak (about 0.96 in these runs,
    where warm-up takes about 4% of the time). It gives several kinds of model the same training time without
    guessing their speed. Warm-up still counts steps, not seconds: the length of a step is not known before it
    runs, and this way every kind warms up over the same 5 steps. Steps count from 0, as in StepSchedule."""

    def __init__(self, limit_seconds, warmup):
        if limit_seconds <= 0:
            raise ValueError("the time limit must be above 0")
        self.limit, self.warm = limit_seconds, max(1, warmup)

    def scale(self, step, elapsed):
        if step < self.warm:
            return (step + 1) / self.warm
        return max(0.1, 1 - 0.9 * elapsed / self.limit)


class Batcher:
    """Endless shuffled batches. Each pass over the data uses a new order; a last batch that is not full is
    skipped."""

    def __init__(self, examples, tokenizer, size, rng, prompt_format=None):
        if size < 1 or len(examples) < size:
            raise ValueError(f"a batch needs at least 1 example and at most {len(examples)} (got {size})")
        self.examples, self.tokenizer, self.size, self.rng = examples, tokenizer, size, rng
        self.format = prompt_format or PromptFormat()
        # The padding is the end token, which also appears inside real text (it ends the user's turn and the
        # answer). So `real` and the labels are built from each row's length, never from "ids != pad_id",
        # which would also hide the answer's own end token, the one that teaches the model to stop.
        self.pad_id = tokenizer.token_id(self.format.END)

    def __iter__(self):
        order = list(range(len(self.examples)))
        while True:
            self.rng.shuffle(order)
            for start in range(0, len(order) - self.size + 1, self.size):
                yield self.encode([self.examples[i] for i in order[start:start + self.size]])

    def encode(self, batch):
        """Token numbers of prompt + answer, padded on the right. Labels copy the answer's numbers and mark the
        prompt and the padding NOT_SCORED. real is True where a token is not padding: it covers the prompt too,
        while the labels score only the answer.

        The model needs no padding mask here: the padding comes after the text, and a token only looks at the
        tokens before it. Only the MoE kind uses `real`, to send no padding to its experts.

        One short row, with the prompt ...JSON:<|im_start|>assistant and the answer {"action"...}<|im_end|>:
            ids     ... assistant \n  {"  action  ...  }   <|im_end|>  <|im_end|>
            labels  ... -100      -100 {"  action  ...  }   <|im_end|>  -100
            real    ... T         T   T   T       ...  T   T           F
        The first <|im_end|> ends the answer and is scored; the second one is padding and is not (real: T for
        every token that is not padding, F for padding). In the loss,
        the hidden state at each position predicts the label one position to the right (lesson 5 shows this
        shift as a table)."""
        rows = []  # (token numbers, labels) of each example, before padding
        for example in batch:
            prompt = self.tokenizer.encode(self.format.prompt(example.message))
            answer = self.tokenizer.encode(self.format.target(example.answer))
            rows.append((prompt + answer, [NOT_SCORED] * len(prompt) + answer))
        width = max(len(row_ids) for row_ids, _ in rows)
        ids = np.full((len(rows), width), self.pad_id, dtype=np.int64)
        labels = np.full((len(rows), width), NOT_SCORED, dtype=np.int64)
        real = np.zeros((len(rows), width), dtype=bool)
        for row, (row_ids, row_labels) in enumerate(rows):
            ids[row, :len(row_ids)] = row_ids
            labels[row, :len(row_labels)] = row_labels
            real[row, :len(row_ids)] = True
        return ids, labels, real


class Trainer:
    """Fine-tunes a model of the given kind (already applied to the model). Only the answer is scored, not the
    prompt: the model learns to write answers, not to repeat requests."""

    def __init__(self, model, kind, tokenizer, settings):
        if settings.train_layers and kind.name != "dense":
            raise ValueError("train_layers works with the dense kind only: it would freeze the looped gates, or the "
                             "MoE routers and experts of the lower layers")
        if settings.schedule not in ("steps", "time"):
            raise ValueError(f"unknown schedule {settings.schedule!r}: use \"steps\" or \"time\"")
        finite = all(math.isfinite(number) for number in (settings.minutes, settings.lr, settings.balance_weight))
        if not finite or settings.minutes <= 0 or settings.lr <= 0 or settings.warmup < 0 or \
                settings.balance_weight < 0 or settings.batch < 1 or (settings.steps is not None and settings.steps < 1):
            raise ValueError("minutes (a real number) and lr must be above 0, warmup and balance_weight 0 or more, "
                             "batch and steps at least 1")
        self.model, self.kind, self.tokenizer, self.settings = model, kind, tokenizer, settings
        self.weights = self.trainable_weights()
        self.optimizer = AdamW(self.weights, lr=settings.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def trainable_weights(self):
        """Every weight (train_layers 0), or only the top `train_layers` layers and the final norm. With
        train_layers above 0, the embedding table, and so the tied output layer, stays frozen."""
        layers, model = self.settings.train_layers, self.model
        if not 0 <= layers <= len(model.model.layers):
            raise ValueError(f"train_layers must be from 0 (every weight) to {len(model.model.layers)}")
        for weight in model.parameters():
            weight.requires_grad = layers == 0
        if layers:
            for part in [*model.model.layers[-layers:], model.model.norm]:
                for weight in part.parameters():
                    weight.requires_grad = True
        return [w for w in model.parameters() if w.requires_grad]

    def losses(self, ids, labels, real):
        """The answer loss (cross-entropy on the answer tokens) and the kind's extra loss, for one batch. The
        output layer runs only where a token is scored: that saves working out 49,152 scores for every prompt and
        padding token, which the loss would ignore.

        The shift: hidden[:, :-1] pairs each position with labels[:, 1:], the label one place to its right. So the
        last token of the prompt is the one that predicts the first token of the answer."""
        hidden, extra = self.kind.training_pass(self.model, ids, real)
        hidden, labels = hidden[:, :-1], labels[:, 1:]  # position t predicts token t + 1
        scored = labels != NOT_SCORED
        return F.cross_entropy(self.model.lm_head(hidden[scored]), labels[scored]), extra

    def train_step(self, ids, labels, real, lr):
        """One step of the usual training loop: clear the old gradients, compute the loss, run the backward pass,
        clip the gradients, move the weights. Returns the answer loss, for the run log."""
        self.model.train()  # training mode: a loaded model starts in test mode, where MoE gives no balance loss
        self.optimizer.lr = lr
        self.optimizer.zero_grad()  # before the step, so no old gradient can sneak in
        answer, extra = self.losses(ids, labels, real)
        (answer + self.settings.balance_weight * extra).backward()
        clip_grad_norm(self.weights, 1.0)
        self.optimizer.step()
        return answer.item()

    def train(self, examples, speedtest=0):
        """Runs the steps and returns the run record (with the loss, time and learning rate of every step).
        The clock starts at the first step; the loop stops before a step would end past the time limit.
        A speed test (speedtest > 0) trains for real: the model and the optimizer have changed afterwards."""
        if speedtest < 0:
            raise ValueError("speedtest must be 0 (train for real) or more")
        settings, model = self.settings, self.model
        batches = iter(Batcher(examples, self.tokenizer, settings.batch, random.Random(settings.seed)))
        planned, limit = speedtest or settings.planned_steps(), settings.minutes * 60
        clock = settings.schedule == "time" and not speedtest
        schedule = TimeSchedule(limit, settings.warmup) if clock else StepSchedule(planned, settings.warmup)
        model.train()
        log, started, step_seconds = [], time.monotonic(), 0.0
        stop = "speed test done" if speedtest else "planned steps done"
        try:
            for step in range(planned):
                elapsed = time.monotonic() - started
                if not speedtest and elapsed + step_seconds > limit:
                    stop = f"time limit: the next step would end after {settings.minutes} minutes"
                    break
                scale = schedule.scale(step, elapsed)
                begin = time.monotonic()
                ids, labels, real = next(batches)
                loss = self.train_step(ids, labels, real, settings.lr * scale)
                step_seconds = time.monotonic() - begin
                # "loss" is the answer loss only, so it can be compared across the three kinds. The log counts
                # steps from 1; the schedules above count them from 0.
                log.append({"step": step + 1, "loss": round(loss, 4), "seconds": round(step_seconds, 2),
                            "tokens": int(real.sum()), "lr": settings.lr * scale})
                print(f"step {step + 1:4d}  loss {loss:.4f}  {step_seconds:5.2f} s  "
                      f"elapsed {time.monotonic() - started:6.1f} s", flush=True)
        finally:  # test mode again even after an error: in training mode, the MoE layers keep making balance losses
            model.eval()
        return {"arch": self.kind.to_dict(), "weights": f"{count_weights(model):,} weights", "steps_done": len(log),
                "steps_planned": planned, "stop": stop, "training_seconds": round(time.monotonic() - started, 1),
                "examples_seen": len(log) * settings.batch, "train_rows": len(examples),
                "training_settings": asdict(settings), "log": log}
