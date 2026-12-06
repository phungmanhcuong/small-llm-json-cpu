"""Training details, checked on a small random model with the real tokenizer (no download needed)."""
import random
from pathlib import Path

import pytest
import torch

from smalljson.data import DatasetBuilder
from smalljson.kinds import Dense, ExpertFeedForward, Looped, MixtureOfExperts
from smalljson.model import FeedForward, LanguageModel, ModelConfig
from smalljson.prompt import PromptFormat
from smalljson.tokenizer import ByteLevelBPETokenizer
from smalljson.training import NOT_SCORED, Batcher, StepSchedule, TimeSchedule, Trainer, TrainingSettings

TOKENIZER = ByteLevelBPETokenizer.from_file(Path(__file__).resolve().parent / "fixtures" / "smollm2_tokenizer.json")
EXAMPLES = DatasetBuilder(1).make_files(train=24, train_only=True)["train"]


def small_model(kind=None):
    torch.manual_seed(0)
    model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8))
    if kind:
        kind.apply(model)
    return model


def a_batch(size=3):
    return Batcher(EXAMPLES, TOKENIZER, size, random.Random(0)).encode(EXAMPLES[:size])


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
    with torch.no_grad():
        together = model.hidden_states(ids)
        for row in range(ids.shape[0]):
            length = int(real[row].sum())
            alone = model.hidden_states(ids[row:row + 1, :length])
            assert torch.allclose(together[row, :length], alone[0], atol=1e-5)


def test_answer_loss_is_cross_entropy_on_the_answer_tokens():
    model = small_model()
    ids, labels, real = a_batch()
    trainer = Trainer(model, Dense(), TOKENIZER, TrainingSettings())
    with torch.no_grad():
        logits = model(ids)[:, :-1]
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                                                     ignore_index=NOT_SCORED)
        answer, extra = trainer.losses(ids, labels, real)
        assert torch.allclose(answer, expected, atol=1e-5) and extra == 0  # the dense kind has no extra loss


def test_moe_skips_padding_and_balances_on_real_tokens_only():
    model = small_model(MixtureOfExperts())
    part = next(m for m in model.modules() if isinstance(m, ExpertFeedForward))
    real = torch.ones(2, 10, dtype=torch.bool)
    real[1, 6:] = False  # the second row is shorter: 4 padding positions
    rows = []
    for expert in part.experts:
        expert.register_forward_hook(lambda module, args, out: rows.append(args[0].shape[0]))
    x = torch.randn(2, 10, 32)
    full = part(x)
    rows.clear()
    part.real = real.reshape(-1)
    masked = part(x)
    assert torch.allclose(masked[real], full[real], atol=1e-6)  # real tokens get the same answer
    assert sum(rows) == part.topk * int(real.sum())  # the experts ran on real tokens only
    with_mask = part.balance_loss
    part.real = None
    part(x[real].reshape(1, -1, 32))
    assert torch.isclose(with_mask, part.balance_loss)  # the balance loss counts the real tokens alone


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
    assert kind.name == "dense" or sum(1 for _ in model.parameters()) > sum(1 for _ in small_model().parameters())
    trainer = Trainer(model, kind, TOKENIZER, TrainingSettings(steps=8, batch=4, lr=3e-3, warmup=1))
    run = trainer.train(EXAMPLES)
    losses = [row["loss"] for row in run["log"]]
    assert run["steps_done"] == 8 and run["examples_seen"] == 32 and run["arch"]["arch"] == kind.name
    assert losses[-1] < losses[0]
    assert not model.training  # back in test mode after training


def test_the_time_limit_stops_training():
    trainer = Trainer(small_model(), Dense(), TOKENIZER, TrainingSettings(steps=50, batch=4, minutes=1e-5))
    run = trainer.train(EXAMPLES)
    assert run["steps_done"] == 1 and run["stop"].startswith("time limit")


def test_train_only_the_top_layers():
    model = small_model()
    trainer = Trainer(model, Dense(), TOKENIZER, TrainingSettings(train_layers=2))
    top = {id(w) for part in [*model.model.layers[-2:], model.model.norm] for w in part.parameters()}
    assert {id(w) for w in trainer.weights} == top


def test_the_batcher_refuses_too_few_examples():
    """Gemini review, round 1: fewer examples than one batch made the batcher loop forever."""
    with pytest.raises(ValueError):
        Batcher(EXAMPLES[:3], TOKENIZER, 4, random.Random(0))


def test_train_layers_is_for_the_dense_kind_only():
    """Gemini review, round 1: on a looped model it froze the gates at 0, so the extra passes never counted."""
    with pytest.raises(ValueError, match="dense"):
        Trainer(small_model(Looped()), Looped(), TOKENIZER, TrainingSettings(train_layers=2))


def test_the_step_schedule_never_goes_below_10_percent():
    """Gemini review, round 1: past the planned steps the rate went negative."""
    assert StepSchedule(10, 5).scale(12, 0.0) == 0.1


def test_the_moe_padding_mask_is_cleared_even_after_an_error(monkeypatch):
    model = small_model(MixtureOfExperts())
    trainer = Trainer(model, MixtureOfExperts(), TOKENIZER, TrainingSettings())
    monkeypatch.setattr(model, "hidden_states", lambda ids: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        trainer.losses(*a_batch())
    assert all(part.real is None for part in MixtureOfExperts.expert_parts(model))


def test_the_balance_loss_is_computed_only_while_training():
    model = small_model(MixtureOfExperts()).eval()
    ids, _, real = a_batch()
    assert MixtureOfExperts().training_pass(model, ids, real)[1] == 0


def test_a_top_1_router_learns_from_the_answers():
    """Gemini review, round 2: with one expert per token, top / top.sum() is always 1, so the router got no
    gradient from the answers: about 6e-7 here, against about 20 now."""
    torch.manual_seed(0)
    part = ExpertFeedForward(FeedForward(16, 32), experts=4, topk=1)
    part(torch.randn(20, 16, generator=torch.Generator().manual_seed(1))).pow(2).sum().backward()
    assert part.router.weight.grad.norm() > 1e-3


def test_train_layers_counts_from_the_top_and_zero_trains_everything():
    """Gemini review, round 2: 30 of 30 layers unfroze the embeddings, and 0 did not undo an earlier freeze."""
    model = small_model()
    Trainer(model, Dense(), TOKENIZER, TrainingSettings(train_layers=4))
    assert not model.model.embed_tokens.weight.requires_grad and model.model.layers[0].mlp.up_proj.weight.requires_grad
    trainer = Trainer(model, Dense(), TOKENIZER, TrainingSettings(train_layers=0))
    assert len(trainer.weights) == len(list(model.parameters()))


def test_impossible_kind_settings_are_refused():
    """Gemini review, round 2: a negative start, a single loop, or more experts per token than experts."""
    for kind in (Looped(start=-2), Looped(loops=1)):
        with pytest.raises(ValueError):
            kind.apply(small_model())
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
    model(a_batch()[0])
    assert all(part.balance_loss is not None for part in parts)
    model.eval()
    model(a_batch()[0])
    assert all(part.balance_loss is None for part in parts)


def test_an_unknown_schedule_is_refused():
    """Gemini review, round 3: any other word silently meant the step schedule."""
    with pytest.raises(ValueError, match="schedule"):
        Trainer(small_model(), Dense(), TOKENIZER, TrainingSettings(schedule="clock"))


def test_the_balance_loss_is_counted_once():
    model = small_model(MixtureOfExperts()).train()
    ids, _, real = a_batch()
    _, extra = MixtureOfExperts().training_pass(model, ids, real)
    assert extra > 0 and all(part.balance_loss is None for part in MixtureOfExperts.expert_parts(model))


def test_old_gradients_do_not_change_the_first_step():
    """Gemini review, round 4: gradients were cleared only after a step, so leftovers changed the first one."""
    def first_step(stale):
        model = small_model()
        if stale:
            for weight in model.parameters():
                weight.grad = torch.full_like(weight, 100.0)
        Trainer(model, Dense(), TOKENIZER, TrainingSettings(steps=1, batch=4)).train(EXAMPLES)
        return model.model.layers[0].mlp.up_proj.weight.detach().clone()
    assert torch.equal(first_step(stale=False), first_step(stale=True))


def test_a_speed_test_is_recorded_as_one_and_settings_are_checked():
    """Gemini review, round 4: a speed test reported its planned steps as 60 and "planned steps done"."""
    run = Trainer(small_model(), Dense(), TOKENIZER, TrainingSettings(batch=4)).train(EXAMPLES, speedtest=2)
    assert run["steps_planned"] == 2 and run["stop"] == "speed test done"
    assert TrainingSettings(schedule="time").planned_steps() > 60 and TrainingSettings().planned_steps() == 60
    for settings in (TrainingSettings(train_layers=99), TrainingSettings(minutes=0)):
        with pytest.raises(ValueError):
            Trainer(small_model(), Dense(), TOKENIZER, settings)
    with pytest.raises(ValueError):
        TimeSchedule(0, 5)


def test_one_training_step_uses_training_mode():
    """Gemini review, round 8: train_step on a model in test mode (as Checkpoint.load gives it) left the MoE
    layers in test mode, so they made no load-balancing loss."""
    model = small_model(MixtureOfExperts()).eval()
    Trainer(model, MixtureOfExperts(), TOKENIZER, TrainingSettings()).train_step(*a_batch(), lr=2e-4)
    assert model.training
