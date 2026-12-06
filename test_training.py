"""Training details found in review rounds 2 and 3, each checked on a tiny random model."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import architectures as A
import train


def tiny():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                      tie_word_embeddings=True, pad_token_id=0)
    return transformers.LlamaForCausalLM(config)


def batch():
    ids = torch.randint(3, 96, (2, 10), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0  # the second row is shorter: 4 padding positions
    target = ids.clone()
    target[:, :4] = -100
    target[mask == 0] = -100
    return ids, target, mask


def test_a_training_step_builds_no_generation_cache(monkeypatch):
    built = []
    real = transformers.models.llama.modeling_llama.DynamicCache

    class Counting(real):
        def __init__(self, *args, **kwargs):
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(transformers.models.llama.modeling_llama, "DynamicCache", Counting)
    model = tiny().train()
    train.answer_loss(model, *batch())
    assert built == []


def test_moe_skips_padding_and_balances_on_real_tokens_only():
    model = A.transform(tiny(), {"arch": "moe", **A.DEFAULTS["moe"]}).train()
    _, _, mask = batch()
    real = mask.bool()  # 16 real tokens, 4 padding
    moe = next(m for m in model.modules() if isinstance(m, A.MoEFeedForward))
    rows = []
    for expert in moe.experts:
        expert.register_forward_hook(lambda module, args, out: rows.append(args[0].shape[0]))
    x = torch.randn(2, 10, 32)
    full = moe(x)
    rows.clear()
    moe.token_mask = real.reshape(-1)
    masked = moe(x)
    assert torch.allclose(masked[real], full[real], atol=1e-6)  # real tokens get the same answer
    assert sum(rows) == moe.topk * int(real.sum())  # the experts ran on real tokens only
    with_mask = moe.aux
    moe.token_mask = None
    moe(x[real].reshape(1, -1, 32))
    assert torch.isclose(with_mask, moe.aux)  # the balance loss counts the real tokens alone


def test_learning_rate_schedule():
    scales = [train.lr_scale(step, 60, 5) for step in range(60)]
    assert scales[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert scales[5] < 1.0  # the peak is not repeated
    assert abs(scales[-1] - 0.1) < 1e-9  # ends at exactly 10%
    assert train.lr_scale(0, 10, 0) == 1.0  # no warm-up: no division by zero


def test_time_schedule_falls_with_the_clock():
    limit = 600.0
    assert [train.lr_scale_time(s, 0.0, limit, 5) for s in range(5)] == [0.2, 0.4, 0.6, 0.8, 1.0]  # warm-up as before
    assert train.lr_scale_time(5, 0.0, limit, 5) == 1.0
    assert abs(train.lr_scale_time(50, 300.0, limit, 5) - 0.55) < 1e-9  # halfway through the time: 55%
    assert abs(train.lr_scale_time(99, limit, limit, 5) - 0.1) < 1e-9  # 10% at the limit
    assert train.lr_scale_time(99, 2 * limit, limit, 5) == 0.1  # never below 10%
