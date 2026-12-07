"""Training details, checked on a small random model with the real tokenizer (no download needed), and against
the numbers PyTorch gave before the engine replaced it."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from smalljson.core import training
from smalljson.core.model import hidden_states, scores
from smalljson.core.training import encode, fine_tune, loss, optimizer, step
from smalljson.math import Tensor, no_grad
from smalljson.parts.data.prompt import PromptFormat
from smalljson.parts.kinds import Dense, ExpertFeedForward, Looped, MixtureOfExperts
from smalljson.parts.layers import manual_seed
from smalljson.parts.model import FeedForward, LanguageModel, ModelConfig
from smalljson.parts.training import NOT_SCORED, Batch, Batcher, StepSchedule, TimeSchedule, TrainingSettings
from smalljson.support.checkpoint import Checkpoint, read_tokenizer
from smalljson.support.data import DatasetBuilder
from smalljson.support.weights import SafetensorsFile

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKENIZER = read_tokenizer(FIXTURES / "smollm2_tokenizer.json")
EXAMPLES = DatasetBuilder(1).make_files(train=24, train_only=True)["train"]
REFERENCE = FIXTURES / "torch_reference"


def small_model(kind=None):
    manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8))
    if kind:
        kind.apply(model)
    return model


def a_batch(size=3):
    return encode(EXAMPLES[:size], TOKENIZER)


def prepare(model, kind, settings):
    """What fine_tune does before its first step: check the settings, pick the weights to train."""
    settings.check(kind)
    return model.weights_to_train(settings.train_layers)


def count_expert_rows(part, rows):
    """Makes every expert of `part` add the number of token rows it gets to `rows`."""
    for expert in part.experts:
        expert.forward = noting_rows(expert.forward, rows)


def noting_rows(forward, rows):
    def forward_and_note(x):
        rows.append(x.shape[0])
        return forward(x)
    return forward_and_note


def test_labels_score_only_the_answer():
    ids, labels, real = a_batch()
    for row, example in enumerate(EXAMPLES[:3]):
        scored = labels[row][labels[row] != NOT_SCORED].tolist()
        assert TOKENIZER.decode(scored) == example.answer.to_json() + PromptFormat.END
        length = int(real[row].sum())
        prompt = len(TOKENIZER.encode(PromptFormat().prompt(example.message)))
        assert (labels[row, :prompt] == NOT_SCORED).all() and (labels[row, length:] == NOT_SCORED).all()
        assert (ids[row, length:] == TOKENIZER.token_id(PromptFormat.END)).all()  # padding after the text


def test_padding_after_the_text_changes_nothing():
    """Why training needs no padding mask: padding comes after the text, and a token never sees later tokens."""
    model = small_model()
    ids, _, real = a_batch()
    with no_grad():
        together = hidden_states(model, ids).data
        for row in range(ids.shape[0]):
            length = int(real[row].sum())
            alone = hidden_states(model, ids[row:row + 1, :length]).data
            assert np.allclose(together[row, :length], alone[0], atol=1e-5)


def test_answer_loss_is_cross_entropy_on_the_answer_tokens():
    model = small_model()
    ids, labels, real = a_batch()
    with no_grad():
        logits = scores(model, hidden_states(model, ids)).data[:, :-1].astype(np.float64)
        targets = labels[:, 1:]
        log_p = logits - logits.max(-1, keepdims=True)
        log_p -= np.log(np.exp(log_p).sum(-1, keepdims=True))
        scored = targets != NOT_SCORED
        expected = -log_p[scored, targets[scored]].mean()  # minus the log-probability of each answer token
        answer, extra = loss(model, Dense(), Batch(ids, labels, real))
    assert np.isclose(answer.item(), expected, atol=1e-5) and extra.item() == 0  # the dense kind has no extra loss


def test_moe_skips_padding_and_balances_on_real_tokens_only():
    model = small_model(MixtureOfExperts())
    part = next(m for m in model.modules() if isinstance(m, ExpertFeedForward))
    real = np.ones((2, 10), dtype=bool)
    real[1, 6:] = False  # the second row is shorter: 4 padding positions
    rows = []
    count_expert_rows(part, rows)
    x = Tensor(np.random.default_rng(0).standard_normal((2, 10, 32)).astype(np.float32))
    full = part(x).data
    rows.clear()
    part.real = real.reshape(-1)
    masked = part(x).data
    assert np.allclose(masked[real], full[real], atol=1e-6)  # real tokens get the same answer
    assert sum(rows) == part.topk * int(real.sum())  # the experts ran on real tokens only
    with_mask = part.balance_loss.item()
    part.real = None
    part(Tensor(x.data[real].reshape(1, -1, 32)))
    assert np.isclose(with_mask, part.balance_loss.item())  # the balance loss counts the real tokens alone


def test_learning_rate_schedule():
    scales = [StepSchedule(60, 5).scale(step, 0.0) for step in range(60)]
    assert scales[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert scales[5] < 1.0  # the peak is not repeated
    assert abs(scales[-1] - 0.1) < 1e-9  # ends at exactly 10%
    assert StepSchedule(10, 0).scale(0, 0.0) == 1.0  # no warm-up: no division by zero


def test_time_schedule_falls_with_the_clock():
    clock = TimeSchedule(600.0, 5)
    assert [clock.scale(s, 0.0) for s in range(5)] == [0.2, 0.4, 0.6, 0.8, 1.0]  # warm-up as before
    assert clock.scale(5, 0.0) == 1.0
    assert abs(clock.scale(50, 300.0) - 0.55) < 1e-9  # halfway through the time: 55%
    assert abs(clock.scale(99, 600.0) - 0.1) < 1e-9  # 10% at the limit
    assert clock.scale(99, 1200.0) == 0.1  # never below 10%


@pytest.mark.parametrize("kind", [Dense(), Looped(), MixtureOfExperts()], ids=lambda k: k.name)
def test_a_short_run_learns(kind):
    model = small_model(kind)
    assert kind.name == "dense" or len(model.parameters()) > len(small_model().parameters())
    run = fine_tune(model, kind, TOKENIZER, EXAMPLES, TrainingSettings(steps=8, batch=4, lr=3e-3, warmup=1))
    losses = [row["loss"] for row in run["log"]]
    assert run["steps_done"] == 8 and run["examples_seen"] == 32 and run["arch"]["arch"] == kind.name
    assert losses[-1] < losses[0]
    assert not model.training  # back in test mode after training


@pytest.mark.parametrize("kind", [Dense(), Looped(), MixtureOfExperts()], ids=lambda k: k.name)
def test_training_gives_what_pytorch_gave(kind):
    """Before the engine replaced PyTorch, PyTorch recorded what it computed for the tiny model on one batch
    (tests/fixtures/torch_reference/, from the same start weights). The engine must give the same:

    - the losses to about 6 digits;
    - every gradient, as 32-bit numbers like the weights, to within 2e-4 of its table's largest number. Why not
      closer? Both are rounded 32-bit results. Compared with the same gradients worked out in 64-bit numbers
      (on a Mac), ours were off by up to 3.7e-5 and PyTorch's by up to 5.5e-5, both on the MoE router. So the
      two can differ by about the sum of those (measured: 7.9e-5);
    - the weights after two training steps (clipping, then AdamW): at least 99% within 1e-4, and none off by more
      than one step (0.01). Why not all? AdamW makes every step about the same size, so where a gradient is nearly
      0, or nearly cancels the last step, a rounding difference decides the direction. Measured: the same code
      differs from itself that much when its start weights are nudged by one part in ten million."""
    reference = json.loads((REFERENCE / "reference.json").read_text(encoding="utf-8"))
    recorded = reference["kinds"][kind.name]
    batch = [np.array(reference["batch"][key]) for key in ("ids", "labels", "real")]
    batch[2] = batch[2].astype(bool)
    model, _ = Checkpoint(FIXTURES / "tiny_llama").load()
    kind.apply(model)
    if kind.name != "dense":  # the gates (0.5) and the routers' random start weights that PyTorch used
        model.load_state_dict(SafetensorsFile(REFERENCE / f"{kind.name}_start.safetensors").read())
    settings = TrainingSettings(lr=reference["learning_rate"], warmup=1, balance_weight=reference["balance_weight"])
    adamw = optimizer(prepare(model, kind, settings), settings.lr)
    model.train()
    answer, extra = loss(model, kind, Batch(*batch))
    (answer + settings.balance_weight * extra).backward()
    assert np.isclose(answer.item(), recorded["answer_loss"], rtol=1e-5)
    assert np.isclose(extra.item(), recorded["balance_loss"], rtol=1e-5, atol=1e-7)
    expected = SafetensorsFile(REFERENCE / f"{kind.name}_grads.safetensors").read()
    grads = {name: weight.grad for name, weight in model.named_parameters()}
    assert set(grads) == set(expected)
    for name, grad in grads.items():
        assert grad.dtype == np.float32, name
        assert np.abs(grad - expected[name]).max() <= 2e-4 * np.abs(expected[name]).max() + 1e-9, name
    for weight in model.parameters():
        weight.grad = None
    losses = [step(model, kind, adamw, Batch(*batch), settings.lr, settings.balance_weight) for _ in range(2)]
    assert np.allclose(losses, recorded["step_losses"], rtol=1e-3)
    after = SafetensorsFile(REFERENCE / f"{kind.name}_after_2_steps.safetensors").read()
    gaps = np.concatenate([np.abs(model.state_dict()[name] - values).ravel() for name, values in after.items()])
    assert (gaps <= 1e-4).mean() >= 0.99 and gaps.max() <= 0.01


def test_the_time_limit_stops_training():
    run = fine_tune(small_model(), Dense(), TOKENIZER, EXAMPLES, TrainingSettings(steps=50, batch=4, minutes=1e-5))
    assert run["steps_done"] == 1 and run["stop"].startswith("time limit")


def test_train_only_the_top_layers():
    model = small_model()
    weights = model.weights_to_train(2)
    top = {id(w) for part in [*model.model.layers[-2:], model.model.norm] for w in part.parameters()}
    assert {id(w) for w in weights} == top


def test_the_batcher_refuses_too_few_examples():
    """Gemini review, round 1: fewer examples than one batch made the batcher loop forever."""
    with pytest.raises(ValueError):
        Batcher(EXAMPLES[:3], 4, random.Random(0))


def test_train_layers_is_for_the_dense_kind_only():
    """Gemini review, round 1: on a looped model it froze the gates at 0, so the extra passes never counted."""
    with pytest.raises(ValueError, match="dense"):
        prepare(small_model(Looped()), Looped(), TrainingSettings(train_layers=2))


def test_the_step_schedule_never_goes_below_10_percent():
    """Gemini review, round 1: past the planned steps the rate went negative."""
    assert StepSchedule(10, 5).scale(12, 0.0) == 0.1


def test_the_moe_padding_mask_is_cleared_even_after_an_error(monkeypatch):
    model = small_model(MixtureOfExperts())
    monkeypatch.setattr(training, "hidden_states", lambda model, ids: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        loss(model, MixtureOfExperts(), a_batch())
    assert all(part.real is None for part in MixtureOfExperts.expert_parts(model))


def test_the_balance_loss_is_computed_only_while_training():
    model = small_model(MixtureOfExperts()).eval()
    ids, _, real = a_batch()
    with MixtureOfExperts().training_pass(model, real) as training_pass:
        hidden_states(model, ids)
        assert training_pass.extra_loss().item() == 0


def test_a_top_1_router_learns_from_the_answers():
    """Gemini review, round 2: with one expert per token, top / top.sum() is always 1, so the router got no
    gradient from the answers: about 6e-7 then, against about 20 with top / top.detach()."""
    manual_seed(0)
    part = ExpertFeedForward(FeedForward(16, 32), experts=4, topk=1)
    out = part(Tensor(np.random.default_rng(1).standard_normal((20, 16)).astype(np.float32)))
    (out * out).sum().backward()
    assert np.linalg.norm(part.router.weight.grad) > 1e-3


def test_train_layers_counts_from_the_top_and_zero_trains_everything():
    """Gemini review, round 2: 30 of 30 layers unfroze the embeddings, and 0 did not undo an earlier freeze."""
    model = small_model()
    model.weights_to_train(4)
    assert not model.model.embed_tokens.weight.requires_grad and model.model.layers[0].mlp.up_proj.weight.requires_grad
    assert len(model.weights_to_train(0)) == len(model.parameters())


def test_impossible_kind_settings_are_refused():
    """Gemini review, round 2: a negative start, a single loop, or more experts per token than experts."""
    for settings in ({"start": -2}, {"loops": 1}):  # refused when made (round 5 of the NumPy review)
        with pytest.raises(ValueError):
            Looped(**settings).apply(small_model())
    for settings in ({"experts": 2, "topk": 4}, {"every": 0}, {"experts": 1}):
        with pytest.raises(ValueError):
            MixtureOfExperts(**settings)
    with pytest.raises(ValueError):
        MixtureOfExperts(every=9).apply(small_model())


def test_an_old_balance_loss_is_cleared_by_the_next_forward_pass():
    """Gemini review, round 2: after a training step, a test-mode pass left the old loss (and its graph) behind."""
    model = small_model(MixtureOfExperts())
    parts = MixtureOfExperts.expert_parts(model)
    model.train()
    hidden_states(model, a_batch()[0])
    assert all(part.balance_loss is not None for part in parts)
    model.eval()
    hidden_states(model, a_batch()[0])
    assert all(part.balance_loss is None for part in parts)


def test_an_unknown_schedule_is_refused():
    """Gemini review, round 3: any other word silently meant the step schedule."""
    with pytest.raises(ValueError, match="schedule"):
        prepare(small_model(), Dense(), TrainingSettings(schedule="clock"))


def test_the_balance_loss_is_counted_once():
    model = small_model(MixtureOfExperts()).train()
    ids, _, real = a_batch()
    with MixtureOfExperts().training_pass(model, real) as training_pass:
        hidden_states(model, ids)
        extra = training_pass.extra_loss()
    assert extra.item() > 0 and all(part.balance_loss is None for part in MixtureOfExperts.expert_parts(model))


def test_old_gradients_do_not_change_the_first_step():
    """Gemini review, round 4: gradients were cleared only after a step, so leftovers changed the first one."""
    def first_step(stale):
        model = small_model()
        if stale:
            for weight in model.parameters():
                weight.grad = np.full_like(weight.data, 100.0)
        fine_tune(model, Dense(), TOKENIZER, EXAMPLES, TrainingSettings(steps=1, batch=4))
        return model.model.layers[0].mlp.up_proj.weight.data.copy()
    assert np.array_equal(first_step(stale=False), first_step(stale=True))


def test_a_speed_test_is_recorded_as_one_and_settings_are_checked():
    """Gemini review, round 4: a speed test reported its planned steps as 60 and "planned steps done"."""
    run = fine_tune(small_model(), Dense(), TOKENIZER, EXAMPLES, TrainingSettings(batch=4), speedtest=2)
    assert run["steps_planned"] == 2 and run["stop"] == "speed test done"
    assert TrainingSettings(schedule="time").planned_steps() > 60 and TrainingSettings().planned_steps() == 60
    for settings in (TrainingSettings(train_layers=99), TrainingSettings(minutes=0)):
        with pytest.raises(ValueError):
            prepare(small_model(), Dense(), settings)
    with pytest.raises(ValueError):
        TimeSchedule(0, 5)


def test_one_training_step_uses_training_mode():
    """Gemini review, round 8: train_step on a model in test mode (as Checkpoint.load gives it) left the MoE
    layers in test mode, so they made no load-balancing loss."""
    model = small_model(MixtureOfExperts()).eval()
    step(model, MixtureOfExperts(), optimizer(model.weights_to_train(), 2e-4), a_batch(), 2e-4, 0.01)
    assert model.training


def test_the_moe_losses_are_cleared_after_an_error_midway():
    """Gemini review of the NumPy version, round 1: when a training pass failed halfway, the expert parts that had
    already run kept their balance loss (and its computation graph)."""
    model = small_model(MixtureOfExperts()).train()
    parts = MixtureOfExperts.expert_parts(model)

    def fail(x):
        raise ZeroDivisionError
    parts[1].forward = fail  # the second expert part fails; the first one has made its loss by then
    ids, _, real = a_batch()
    with pytest.raises(ZeroDivisionError), MixtureOfExperts().training_pass(model, real):
        hidden_states(model, ids)
    assert all(part.balance_loss is None and part.real is None for part in parts)


def test_training_ends_in_test_mode_even_after_an_error(monkeypatch):
    """Gemini review of the NumPy version, round 2: when a step failed, the model stayed in training mode, where
    its MoE layers keep making balance losses."""
    model = small_model(MixtureOfExperts())
    monkeypatch.setattr(training, "step", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        fine_tune(model, MixtureOfExperts(), TOKENIZER, EXAMPLES, TrainingSettings(steps=3, batch=4))
    assert not model.training


def test_impossible_training_numbers_are_refused():
    """Gemini review of the NumPy version, round 3: minutes NaN turned the time limit off, a negative learning
    rate trained the wrong way, and steps -5 or a speed test of -1 step trained nothing without a word."""
    for settings in (TrainingSettings(minutes=float("nan")), TrainingSettings(lr=-2e-4), TrainingSettings(warmup=-1),
                     TrainingSettings(balance_weight=-0.01), TrainingSettings(steps=-5), TrainingSettings(batch=0)):
        with pytest.raises(ValueError):
            prepare(small_model(), Dense(), settings)
    with pytest.raises(ValueError, match="speedtest"):
        fine_tune(small_model(), Dense(), TOKENIZER, EXAMPLES, TrainingSettings(batch=4), speedtest=-1)


def test_endless_or_undefined_numbers_are_refused():
    """Gemini review of the NumPy version, round 4: a learning rate of infinity, or a balance weight of NaN,
    went through the checks and broke the weights."""
    for settings in (TrainingSettings(lr=float("inf")), TrainingSettings(balance_weight=float("nan"))):
        with pytest.raises(ValueError):
            prepare(small_model(), Dense(), settings)


def test_a_looped_kind_checks_its_settings_when_made():
    """Gemini review of the NumPy version, round 5: Looped(loops=1) was accepted until apply(), while the MoE
    kind checks its settings when it is made."""
    for settings in ({"loops": 1}, {"start": -2}):
        with pytest.raises(ValueError):
            Looped(**settings)
