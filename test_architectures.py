"""Dense, looped and MoE versions of a model, checked on a tiny random model (no download needed)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import architectures as A

PROMPT = torch.randint(3, 96, (2, 12), generator=torch.Generator().manual_seed(1))


def tiny():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                      tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return transformers.LlamaForCausalLM(config).eval()


def logits(model):
    with torch.no_grad():
        return model(input_ids=PROMPT).logits


def arch(kind):
    return {"arch": kind, **A.DEFAULTS[kind]}


def test_moe_starts_with_the_dense_answers():
    dense = tiny()
    before = logits(dense)
    moe = A.transform(dense, arch("moe"))
    assert torch.allclose(logits(moe), before, atol=1e-5)
    assert float(A.balance_loss(moe)) > 0


def as_if_trained(model):
    """Set every loop gate to 0.5, as training might: with gates at 0 the extra passes change nothing, so a
    test could not tell whether they work."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, A.GatedPass):
                module.gate.fill_(0.5)
    return model


def test_loop_starts_with_the_dense_answers():
    dense = tiny()
    before = logits(dense)
    loop = A.transform(dense, arch("loop"))
    assert torch.allclose(logits(loop), before, atol=1e-5)
    assert not torch.allclose(logits(as_if_trained(loop)), before, atol=1e-3)  # the extra passes do count once trained


def test_loop_runs_the_top_half_again_with_the_same_weights():
    dense = tiny()
    weights = sum(p.numel() for p in dense.parameters())
    loop = A.transform(dense, arch("loop"))
    passes = loop.model.layers
    assert len(passes) == 6  # 4 layers, then the top 2 again
    assert passes[4].layer is passes[2].layer and passes[5].layer is passes[3].layer
    assert sum(p.numel() for p in loop.parameters()) == weights + 2  # only one gate number per extra pass


def test_loop_scores_the_same_with_and_without_the_cache():
    # Each pass needs its own cache slot; sharing one mixes up the keys and values.
    # The first version of this test compared generated tokens and missed that: the tiny model's choices
    # did not change. Comparing the scores themselves does catch it.
    loop = as_if_trained(A.transform(tiny(), arch("loop")))
    with torch.no_grad():
        full = loop(input_ids=PROMPT[:1], use_cache=False).logits[0, -1]
        cache = transformers.DynamicCache(config=loop.config)
        loop(input_ids=PROMPT[:1, :-1], cache=cache, use_cache=True)
        step = loop(input_ids=PROMPT[:1, -1:], cache=cache, use_cache=True).logits[0, -1]
    assert torch.allclose(full, step, atol=1e-5)


class NoTokenizer:
    def save_pretrained(self, folder):
        pass


@pytest.mark.parametrize("kind", ["dense", "loop", "moe"])
def test_save_and_load_keep_the_answers(tmp_path, kind):
    model = as_if_trained(A.transform(tiny(), arch(kind)))
    before = logits(model)
    A.save_model(model, NoTokenizer(), tmp_path, arch(kind))
    loaded = A.load_model(tmp_path)
    assert torch.allclose(logits(loaded), before, atol=1e-6)


def test_load_refuses_weights_of_another_architecture(tmp_path):
    A.save_model(A.transform(tiny(), arch("moe")), NoTokenizer(), tmp_path, arch("moe"))
    (tmp_path / "arch.json").write_text('{"arch": "loop", "loops": 2}')
    with pytest.raises(ValueError, match="do not fit"):
        A.load_model(tmp_path)


@pytest.mark.parametrize("kind", ["dense", "loop", "moe"])
def test_16_bit_export_loads_back_close_to_the_original(tmp_path, kind):
    # The release stores weights at 16 bits (bfloat16) to halve the download; loading turns them back to 32 bits.
    model = as_if_trained(A.transform(tiny(), arch(kind)))
    before = logits(model)
    A.save_model(model.to(torch.bfloat16), NoTokenizer(), tmp_path, arch(kind))
    loaded = A.load_model(tmp_path)
    assert next(loaded.parameters()).dtype == torch.float32
    assert torch.allclose(logits(loaded), before, atol=5e-2)
