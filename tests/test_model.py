"""The model, its three kinds, and saving and loading, checked on a tiny random model (no download needed)."""
import json
from pathlib import Path

import numpy as np
import pytest

from smalljson.core.model import hidden_states, write
from smalljson.core.model import scores as output_scores
from smalljson.math import no_grad
from smalljson.math.bfloat16 import from_bfloat16, to_bfloat16
from smalljson.parts.kinds import ConvLinear, GatedPass, Looped, MixtureOfExperts, ModelKind
from smalljson.parts.layers import manual_seed
from smalljson.parts.model import KVCache, LanguageModel, ModelConfig, RotaryEmbedding
from smalljson.support.checkpoint import Checkpoint, read_config
from smalljson.support.weights import SafetensorsFile

TINY = Path(__file__).resolve().parent / "fixtures" / "tiny_llama"
EXPECTED = json.loads((TINY / "expected.json").read_text(encoding="utf-8"))
PROMPT = np.random.default_rng(1).integers(3, 96, (2, 12))
KINDS = [{"arch": "dense"}, {"arch": "loop", "loops": 2, "start": None},
         {"arch": "moe", "experts": 4, "topk": 2, "every": 2},
         {"arch": "dynconv", "where": "qkv", "rank": 4, "width": 4},
         {"arch": "dynconv", "where": "all", "rank": 4, "width": 4}]


def tiny(kind=None):
    model, _ = Checkpoint(TINY).load()
    if kind:
        manual_seed(0)  # the MoE router starts random
        ModelKind.from_dict(kind).apply(model)
    return model


def scores(model, ids=PROMPT):
    with no_grad():
        return output_scores(model, hidden_states(model, ids)).data


def as_if_trained(model):
    """Set every loop gate to 0.5, and give the dynamic convolutions small mixing weights, as training might: at 0
    the extra passes and the convolutions change nothing, so a test could not tell whether they work."""
    rng = np.random.default_rng(2)
    for module in model.modules():
        if isinstance(module, GatedPass):
            module.gate.data[...] = 0.5
        if isinstance(module, ConvLinear):
            module.conv_mix.data[...] = rng.normal(0.0, 0.3, module.conv_mix.shape)
            module.conv_still.data[...] = rng.normal(0.0, 0.3, module.conv_still.shape)
    return model


def test_same_scores_as_hugging_face():
    """Recorded with Hugging Face's transformers (PyTorch). The NumPy engine rounds a little differently: about
    1e-5 here. A real mistake is far bigger (see the next test)."""
    got = scores(tiny(), np.array(EXPECTED["input_ids"]))
    assert np.abs(got - np.array(EXPECTED["logits"])).max() < 1e-4


def test_same_greedy_answer_as_hugging_face():
    prompt = EXPECTED["greedy_prompt"][0]
    written = write(tiny(), [prompt], end_id=-1, pad_id=0, max_new_tokens=10)  # -1: never stop early
    assert prompt + written[0] == EXPECTED["greedy_output"][0]


def test_the_check_can_fail():
    """Turning the rotary angles at other speeds must break the match: the score test has teeth."""
    model = tiny()
    model.model.rotary.theta *= 2
    got = scores(model, np.array(EXPECTED["input_ids"]))
    assert np.abs(got - np.array(EXPECTED["logits"])).max() > 1e-3


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k["arch"] + k.get("where", ""))
def test_a_batch_with_padding_writes_what_each_prompt_writes_alone(kind):
    model = as_if_trained(tiny(kind))
    prompts = [[5, 17, 42, 9, 77, 3], [60, 2, 33], [8, 91, 14, 72, 5, 46, 39, 27, 11]]
    alone = [write(model, [p], end_id=-1, pad_id=0, max_new_tokens=8)[0] for p in prompts]
    assert write(model, prompts, end_id=-1, pad_id=0, max_new_tokens=8) == alone


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k["arch"] + k.get("where", ""))
def test_same_scores_with_and_without_the_cache(kind):
    # Each pass needs its own cache entry; sharing one mixes up the keys and values. Comparing generated tokens
    # missed that once (the tiny model's choices did not change). Comparing the scores themselves catches it.
    model = as_if_trained(tiny(kind))
    with no_grad():
        full = output_scores(model, hidden_states(model, PROMPT[:1])).data[0, -1]
        cache = KVCache()
        hidden_states(model, PROMPT[:1, :-1], cache=cache)
        last = hidden_states(model, PROMPT[:1, -1:], np.array([[PROMPT.shape[1] - 1]]), cache=cache)
        step = model.lm_head(last).data[0, -1]
    assert np.allclose(full, step, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS[3:], ids=lambda k: k["where"])
def test_dynconv_cache_with_several_new_tokens_matches_the_whole_text(kind):
    """Gemini code review, round 1: the convolutions must mix in the kept tokens also when a run goes on with more
    than one new token (9 tokens, then 3), not only one at a time."""
    model = as_if_trained(tiny(kind))
    with no_grad():
        full = output_scores(model, hidden_states(model, PROMPT)).data[:, -3:]
        cache = KVCache()
        hidden_states(model, PROMPT[:, :9], cache=cache)
        rest = hidden_states(model, PROMPT[:, 9:], np.broadcast_to(np.arange(9, 12), (2, 3)), cache=cache)
        step = model.lm_head(rest).data
    assert np.allclose(full, step, atol=1e-5)


def test_dynconv_static_control_has_only_the_still_weights():
    """The static control (dynamic False) has one set of mixing weights per layer and none of the token's own; it
    starts with the dense answers too."""
    static = tiny({"arch": "dynconv", "where": "qkv", "rank": 4, "width": 4, "dynamic": False})
    names = [name for name, _ in static.named_parameters() if ".conv_" in name]
    assert names and all(name.endswith("conv_still") for name in names)
    assert np.allclose(scores(static), scores(tiny()), atol=1e-6)


def test_moe_starts_with_the_dense_answers():
    before = scores(tiny())
    moe = tiny(KINDS[2])
    assert np.allclose(scores(moe), before, atol=1e-5)
    with MixtureOfExperts().training_pass(moe.train(), np.ones(PROMPT.shape, dtype=bool)) as training_pass:
        hidden_states(moe, PROMPT)
        extra = training_pass.extra_loss()
    assert extra.item() > 0  # in training mode, the experts also give a load-balancing loss


@pytest.mark.parametrize("kind", KINDS[3:], ids=lambda k: k["where"])
def test_dynconv_starts_with_the_dense_answers_and_then_changes_them(kind):
    """The convolutions start at 0, so the model starts with exactly the dense answers. With mixing weights
    (as_if_trained) the answers change: the convolutions really run."""
    before = scores(tiny())
    conv = tiny(kind)
    assert np.allclose(scores(conv), before, atol=1e-6)
    assert not np.allclose(scores(as_if_trained(conv)), before, atol=1e-3)


def test_moe_sends_only_real_tokens_to_the_experts():
    moe, kind = tiny(KINDS[2]), MixtureOfExperts()
    real = np.ones(PROMPT.shape, dtype=bool)
    real[:, -4:] = False  # the last 4 positions of each row are padding
    part, rows = kind.expert_parts(moe)[0], []
    for expert in part.experts:  # count the token rows each expert really receives
        expert.forward = noting_rows(expert.forward, rows)
    with no_grad(), kind.training_pass(moe, real):
        hidden_states(moe, PROMPT)
    assert sum(rows) == 2 * int(real.sum())  # every real token goes to exactly 2 experts, padding to none
    assert part.real is None


def noting_rows(forward, rows):
    """An expert's forward that also adds the number of token rows it gets to `rows`."""
    def forward_and_note(x):
        rows.append(x.shape[0])
        return forward(x)
    return forward_and_note


def test_loop_starts_with_the_dense_answers_and_runs_the_top_half_again():
    dense = tiny()
    before, weights = scores(dense), dense.count_weights()
    loop = tiny(KINDS[1])
    assert np.allclose(scores(loop), before, atol=1e-6)
    passes = loop.model.extra_passes
    assert [(p.layer_index, p.cache_entry) for p in passes] == [(2, 4), (3, 5)]  # 4 layers, then the top 2 again
    assert loop.count_weights() == weights + 2  # only one gate number per extra pass
    assert not np.allclose(scores(as_if_trained(loop)), before, atol=1e-3)  # the extra passes do count


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k["arch"] + k.get("where", ""))
def test_save_and_load_keep_the_answers(tmp_path, kind):
    model = as_if_trained(tiny(kind))
    before = scores(model)
    Checkpoint(tmp_path).save(model, ModelKind.from_dict(kind))
    loaded, loaded_kind = Checkpoint(tmp_path).load()
    assert loaded_kind.to_dict()["arch"] == kind["arch"]
    assert np.allclose(scores(loaded), before, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k["arch"] + k.get("where", ""))
def test_16_bit_export_loses_only_the_rounding(tmp_path, kind):
    """The release stores weights at 16 bits (bfloat16) to halve the download. Loading turns them back into
    32-bit numbers, which must equal the original weights rounded to 16 bits: the file loses nothing else."""
    model = as_if_trained(tiny(kind))
    Checkpoint(tmp_path).save(model, ModelKind.from_dict(kind), half=True)
    loaded, _ = Checkpoint(tmp_path).load()
    assert loaded.parameters()[0].dtype == np.float32
    for weight in model.parameters():
        weight.data[...] = from_bfloat16(to_bfloat16(weight.data))
    assert np.allclose(scores(loaded), scores(model), atol=1e-6)


def test_load_refuses_weights_of_another_kind(tmp_path):
    Checkpoint(tmp_path).save(tiny(KINDS[2]), MixtureOfExperts())
    (tmp_path / "arch.json").write_text('{"arch": "loop", "loops": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="do not fit"):
        Checkpoint(tmp_path).load()


def test_reads_a_looped_model_saved_by_version_0_1(tmp_path):
    """Version 0.1 wrapped every layer ("model.layers.3.layer.mlp...") and stored the gates as extra layers."""
    model = as_if_trained(tiny(KINDS[1]))
    Checkpoint(tmp_path).save(model, Looped(start=2))
    new_names = SafetensorsFile(tmp_path / "model.safetensors").read()
    old_names = {}
    for name, values in new_names.items():
        if name.startswith("model.extra_passes."):
            old_names[f"model.layers.{4 + int(name.split('.')[2])}.gate"] = values
        elif name.startswith("model.layers."):
            parts = name.split(".")
            old_names[".".join(parts[:3] + ["layer"] + parts[3:])] = values
        else:
            old_names[name] = values
    SafetensorsFile(tmp_path / "model.safetensors").write(old_names)
    loaded, _ = Checkpoint(tmp_path).load()
    assert np.allclose(scores(loaded), scores(model), atol=1e-6)


def test_settings_missing_from_config_get_llama_defaults(tmp_path):
    """Gemini review, round 1: a config.json without rope_theta, or with "head_dim": null, gave None."""
    sizes = {"vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": None}
    (tmp_path / "config.json").write_text(json.dumps(sizes), encoding="utf-8")
    config = read_config(tmp_path / "config.json")
    assert config.rope_theta == 10000.0 and config.head_dim == 8


def test_the_dense_backbone_has_no_loop_parts():
    """Gemini review, round 1: the loop belongs to the looped kind, not to every model."""
    assert not hasattr(tiny().model, "extra_passes")
    assert type(tiny(KINDS[1]).model).__name__ == "LoopedBackbone"


def test_several_new_tokens_after_a_filled_cache():
    """Gemini review, round 2: 3 new tokens after 4 cached ones must see all 4, and the new ones up to
    themselves."""
    model = tiny()
    with no_grad():
        full = hidden_states(model, PROMPT[:1, :7]).data[:, 4:7]
        cache = KVCache()
        hidden_states(model, PROMPT[:1, :4], cache=cache)
        chunk = hidden_states(model, PROMPT[:1, 4:7], np.array([[4, 5, 6]]), cache=cache).data
    assert np.allclose(full, chunk, atol=1e-5)


def test_an_older_llama_config_has_one_key_value_head_per_query_head(tmp_path):
    """Gemini review, round 2: without num_key_value_heads in config.json, SmolLM2's 3 was used."""
    sizes = {"vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
             "num_attention_heads": 4, "rope_theta": 10000.0}
    (tmp_path / "config.json").write_text(json.dumps(sizes), encoding="utf-8")
    assert read_config(tmp_path / "config.json").num_key_value_heads == 4


def test_an_empty_prompt_is_refused():
    with pytest.raises(ValueError):
        write(tiny(), [[5, 17], []], end_id=-1, pad_id=0, max_new_tokens=2)


def test_rotary_angles_are_exact_at_later_positions():
    """Gemini review, round 3: when the turning speeds were rounded (in a 16-bit model), an angle at position 500
    was about 40 degrees off. They are always worked out in 32 bits."""
    cos, _ = RotaryEmbedding(64, 100000.0)(np.array([[500]]))
    speeds = 1.0 / (100000.0 ** (np.arange(0, 64, 2) / 64))
    assert np.allclose(cos[0, 0, :32], np.cos(500 * speeds), atol=1e-4)


def test_positions_continue_after_the_cache():
    """Gemini review, round 3: without positions, new tokens after a filled cache started again at position 0."""
    model = tiny()
    with no_grad():
        full = hidden_states(model, PROMPT[:1, :6]).data[:, 4:6]
        cache = KVCache()
        hidden_states(model, PROMPT[:1, :4], cache=cache)
        after = hidden_states(model, PROMPT[:1, 4:6], cache=cache).data
    assert np.allclose(full, after, atol=1e-5)


def test_llama_defaults_and_a_plain_rope_scaling_entry(tmp_path):
    """Gemini review, round 3: missing settings got SmolLM2's values (tied weights) instead of Llama's, and a
    "rope_scaling" entry of the default type was refused."""
    sizes = {"vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
             "num_attention_heads": 4, "rope_scaling": {"rope_type": "default"}}
    (tmp_path / "config.json").write_text(json.dumps(sizes), encoding="utf-8")
    config = read_config(tmp_path / "config.json")
    assert config.tie_word_embeddings is False and config.rms_norm_eps == 1e-6


def test_a_config_with_only_its_sizes_gets_llama_defaults(tmp_path):
    """Gemini review, round 4: missing sizes got SmolLM2's values, and "rope_type": null was refused."""
    (tmp_path / "config.json").write_text(json.dumps({"rope_scaling": {"rope_type": None, "type": "default"}}),
                                          encoding="utf-8")
    config = read_config(tmp_path / "config.json")
    assert (config.vocab_size, config.hidden_size, config.num_hidden_layers, config.head_dim) == (32000, 4096, 32, 128)


def test_a_config_of_another_model_family_is_refused(tmp_path):
    """Gemini review, round 8: a Qwen2 config was read as a Llama one. Qwen2 adds biases that its config never
    names, so nothing else in the file showed the difference."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 896,
                                                      "num_attention_heads": 14, "num_key_value_heads": 2}),
                                          encoding="utf-8")
    with pytest.raises(ValueError, match="does not support"):
        read_config(tmp_path / "config.json")


def test_a_real_token_mask_that_does_not_fit_is_refused():
    moe = tiny(KINDS[2])
    # 10 tokens; the prompt has 24
    with pytest.raises(ValueError, match="does not fit"), MixtureOfExperts().training_pass(moe, np.ones((2, 5), dtype=bool)):
        hidden_states(moe, PROMPT)


def test_new_parts_take_the_mode_of_the_model():
    """Gemini review, round 6: parts added to a model in test mode started in training mode, so a test-mode MoE
    model still computed its load-balancing loss."""
    for kind in KINDS[1:]:
        model = tiny(kind)  # loaded in test mode, then turned into the kind
        assert not any(module.training for module in model.modules()), kind["arch"]


def test_one_looped_kind_fits_models_of_any_depth():
    """Gemini review, round 6: the first model's middle layer stuck to the kind, so a deeper model got too many
    extra passes."""
    kind = Looped()
    kind.apply(tiny())  # 4 layers: the top 2 run again
    deeper = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8))
    kind.apply(deeper)
    assert kind.start == 3 and [extra.layer_index for extra in deeper.model.extra_passes] == [3, 4, 5]


def test_the_looped_backbone_is_made_of_the_dense_models_own_parts():
    """Gemini review, rounds 6 to 8: the looped backbone skipped its parent's constructor and copied the parts
    over by hand. Now a Backbone is made from its parts, and the looped one gets the dense model's own parts:
    the same objects, so the trained weights and their names stay."""
    model = tiny()
    dense = model.model
    ModelKind.from_dict(KINDS[1]).apply(model)
    assert all(getattr(model.model, part) is getattr(dense, part) for part in ("embed_tokens", "layers", "norm", "rotary"))


def test_a_tied_table_stored_as_lm_head_loads(tmp_path):
    """Gemini review of the NumPy version, round 5: a tied table can be stored under either of its names. Some
    savers keep lm_head.weight; loading such a file was refused, although it fills the same table."""
    Checkpoint(tmp_path).save(tiny(), ModelKind.from_dict(KINDS[0]))
    weights = SafetensorsFile(tmp_path / "model.safetensors").read()
    weights["lm_head.weight"] = weights.pop("model.embed_tokens.weight")
    SafetensorsFile(tmp_path / "model.safetensors").write(weights)
    loaded, _ = Checkpoint(tmp_path).load()
    assert np.allclose(scores(loaded), scores(tiny()), atol=1e-6)
