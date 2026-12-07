"""How a language model learns a task, on one page. core/model.py shows how the model computes.

    FINE-TUNING: a pretrained model learns from examples (fine_tune; step, again and again)
      example      a message and its JSON answer                              parts/data
      batch        the prompt's tokens, then the answer's; only the           encode(), parts/tokenizer, Batcher
                   answer's tokens are scored
      numbers      the model reads the batch: 576 numbers for every token     core/model.py: hidden_states()
      scores       a score for each of the 49,152 possible next tokens,       core/model.py: scores()
                   only where a token is scored, to save work
      loss         how wrong those scores were, on the answer's tokens        loss()
      gradients    loss.backward(): for every weight being trained, which     math/tensor.py
                   way the loss goes up
      new weights  AdamW moves each weight being trained a little the         step(), parts/training (AdamW,
                   other way, by this step's learning rate (it rises,         schedules)
                   then falls)
      kinds        a kind changes the model once, when it is built; in        parts/kinds
                   training, MoE also adds a small balance loss
    TESTING: the model writes each answer one token at a time (answers; core/model.py: write()); an answer counts
    only if all 7 fields are exactly right (score, parts/evaluation)
    Loading and saving models, files and the command line: smalljson/support and the scripts, which call this page.
"""
import random
import time
from typing import NamedTuple

from smalljson.core.model import hidden_states, scores, write
from smalljson.parts.data.prompt import PromptFormat
from smalljson.parts.evaluation import StrictScorer
from smalljson.parts.layers import functions as F
from smalljson.parts.training import (
    NOT_SCORED,
    AdamW,
    Batch,
    Batcher,
    RunLog,
    StepSchedule,
    TimeSchedule,
    clip_grad_norm,
)

FORMAT = PromptFormat()


def fine_tune(model, kind, tokenizer, examples, settings, speedtest=0):
    """The training loop: step after step, until the planned steps are done or the time is up. Returns the run
    record (with the loss, time and learning rate of every step). The model must already be of the given kind.
    A speed test (speedtest > 0) trains for real: the model has changed afterwards."""
    settings.check(kind, speedtest)
    adamw = optimizer(model.weights_to_train(settings.train_layers), settings.lr)  # all, or the top layers
    batches = iter(Batcher(examples, settings.batch, random.Random(settings.seed)))
    planned, limit = speedtest or settings.planned_steps(), settings.minutes * 60
    clock = settings.schedule == "time" and not speedtest
    schedule = TimeSchedule(limit, settings.warmup) if clock else StepSchedule(planned, settings.warmup)
    model.train()
    log, step_seconds = RunLog("speed test done" if speedtest else "planned steps done"), 0.0
    try:
        for number in range(planned):
            elapsed = log.elapsed()
            # Stop before a step that would end past the time limit, judging by how long the last one took.
            if not speedtest and elapsed + step_seconds > limit:
                log.stopped_by(f"time limit: the next step would end after {settings.minutes} minutes")
                break
            lr = settings.lr * schedule.scale(number, elapsed)  # the learning rate rises, then falls
            begin = time.monotonic()
            batch = encode(next(batches), tokenizer)
            loss_value = step(model, kind, adamw, batch, lr, settings.balance_weight)
            step_seconds = time.monotonic() - begin
            log.step(number, loss_value, step_seconds, batch.tokens(), lr)
    finally:  # test mode again even after an error: in training mode, the MoE layers keep making balance losses
        model.eval()
    return log.record(model, kind, settings, planned, len(examples))


def optimizer(weights, lr):
    """AdamW as this project uses it: its two running averages keep 0.9 (of the gradient) and 0.95 (of its square)
    of their old value at each step; no weight decay. parts/training/adamw.py has the update rule."""
    return AdamW(weights, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def step(model, kind, adamw, batch, lr, balance_weight):
    """One step of the usual training loop: forget the old gradients, measure the loss, find the gradients, clip
    them, move the weights. Returns the answer loss, for the run log."""
    model.train()  # training mode: a loaded model starts in test mode, where MoE gives no balance loss
    adamw.lr = lr
    adamw.zero_grad()  # before the step, so no old gradient can sneak in
    answer, extra = loss(model, kind, batch)
    # backward() follows every operation back from the loss, so every weight being trained gets its gradient.
    # MoE's balance loss counts a little (balance_weight); the other kinds have none.
    (answer + balance_weight * extra).backward()
    clip_grad_norm(adamw.weights, 1.0)  # all gradients together longer than 1: shrink them to 1
    adamw.step()  # every weight being trained moves a little, against its gradient
    return answer.item()  # only the answer loss, so that the three kinds compare fairly


def loss(model, kind, batch):
    """The answer loss (cross-entropy on the answer's tokens) and the kind's extra loss, for one batch.

    Training needs no writing loop: the model reads the whole row once and guesses the next token at every place
    at the same time. It cannot peek, because a token never looks ahead (core/model.py).

    The shift: the model's numbers at place t are its guess for token t + 1. So hidden[:, :-1] is paired with
    labels[:, 1:], and the prompt's last place is the one that guesses the answer's first token. The output layer
    runs only where a token is scored: that saves 49,152 scores for every prompt and padding token."""
    with kind.training_pass(model, batch.real) as training_pass:  # MoE: told which tokens are real
        hidden = hidden_states(model, batch.ids)  # (rows, length, 576)
        extra = training_pass.extra_loss()  # MoE's balance loss; 0 for the other kinds
    hidden, labels = hidden[:, :-1], batch.labels[:, 1:]  # place t guesses token t + 1
    scored = labels != NOT_SCORED  # not the prompt, not the padding
    return F.cross_entropy(scores(model, hidden[scored]), labels[scored]), extra


def encode(examples, tokenizer):
    """Examples as one training batch: each row is the prompt's tokens, then the answer's tokens. Only the answer's
    tokens are scored: the model learns to write answers, not to repeat requests. Short rows are padded on the
    right, after the text, where no real token looks at them."""
    rows, answer_starts = [], []
    for example in examples:
        prompt = tokenizer.encode(FORMAT.prompt(example.message))
        answer_starts.append(len(prompt))
        rows.append(prompt + tokenizer.encode(FORMAT.target(example.answer)))
    return Batch.pad(rows, answer_starts, tokenizer.token_id(FORMAT.END))  # the end token pads


class WrittenAnswer(NamedTuple):
    """A written answer: the text before the end token, and whether the model wrote that end token (if not, it ran
    out of room). `finished` only helps to read mistakes; the score looks at the text alone."""
    text: str
    finished: bool


def answers(model, tokenizer, prompts, batch_size=32, max_new_tokens=72, writer=None):
    """Testing: the answer the model writes for each prompt, a batch at a time. The prompts are already in the chat
    format (PromptFormat). The writer is write() from core/model.py, unless a test passes a stand-in."""
    if batch_size < 1:
        raise ValueError("batch must be at least 1")
    model.eval()  # test mode, the mirror of step(). No kind is needed: it changed the model when it was built
    end = tokenizer.token_id(FORMAT.END)
    ids = [tokenizer.encode(prompt) for prompt in prompts]
    written_answers = []
    for start in range(0, len(ids), batch_size):
        # SmolLM2 has no padding token, so the end token pads. That is safe: the mask hides the padding, and only
        # newly written tokens are checked for the end token.
        part = ids[start:start + batch_size]
        written = (writer or write)(model, part, end_id=end, pad_id=end, max_new_tokens=max_new_tokens)
        assert len(written) == len(part)  # one answer per prompt, so the answers line up with the prompts
        written_answers += [WrittenAnswer(FORMAT.answer_part(tokenizer.decode(tokens)), bool(tokens) and tokens[-1] == end)
                            for tokens in written]
    return written_answers


def score(examples, written):
    """An answer counts only if all 7 fields are exactly right (parts/evaluation/scorer.py has the rules)."""
    if len(examples) != len(written):
        raise ValueError("one written answer per example is needed")
    return StrictScorer(FORMAT).score([example.answer.to_dict() for example in examples], [w.text for w in written])
