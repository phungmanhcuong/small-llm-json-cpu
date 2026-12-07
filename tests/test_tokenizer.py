"""Our tokenizer must give exactly the token numbers that Hugging Face's tokenizers give."""
import hashlib
import json
from pathlib import Path

import pytest

from smalljson.parts.tokenizer.tokenizer import ByteLevelBPETokenizer, PieceSplitter
from smalljson.support.data import DatasetBuilder, JsonlFile

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
CASES = json.loads((FIXTURES / "tokenizer_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tokenizer():
    return ByteLevelBPETokenizer.from_file(FIXTURES / "smollm2_tokenizer.json")  # the file's settings: digits split


@pytest.fixture(scope="module")
def tokenizer_like_transformers():
    return ByteLevelBPETokenizer.from_file(FIXTURES / "smollm2_tokenizer.json", split_digits=False)


def all_messages():
    files = DatasetBuilder(20261206).make_files()  # the same bytes as data/ (see test_data.py)
    messages = [e.message for name in ("train", "test_same", "test_new") for e in files[name]]
    return messages + [m for name in ("gemini_train", "gemini_test")
                       for m in JsonlFile(ROOT / "gemini" / f"{name}.jsonl").messages()]


def ids_hash(token_lists):
    return hashlib.sha256(json.dumps(token_lists).encode()).hexdigest()


def test_tricky_texts_match_the_tokenizers_library(tokenizer):
    for case in CASES["tricky"]:
        assert tokenizer.encode(case["text"]) == case["raw_ids"], case["text"]
        assert tokenizer.decode(case["raw_ids"]) == case["raw_decoded"], case["text"]


def test_tricky_texts_match_transformers_without_the_digit_step(tokenizer_like_transformers):
    for case in CASES["tricky"]:
        assert tokenizer_like_transformers.encode(case["text"]) == case["ids"], case["text"]
        assert tokenizer_like_transformers.decode(case["ids"]) == case["decoded"], case["text"]


def test_full_prompts_with_special_tokens(tokenizer, tokenizer_like_transformers):
    for case in CASES["prompts"]:
        assert tokenizer.encode(case["text"]) == case["raw_ids"]
        assert tokenizer_like_transformers.encode(case["text"]) == case["ids"]


def test_all_4000_messages_both_ways(tokenizer, tokenizer_like_transformers):
    """On this project's messages the digit step changes nothing, so both ways give the recorded numbers."""
    messages = all_messages()
    assert len(messages) == CASES["messages"]["count"] and CASES["messages"]["raw_same_as_auto"]
    for each in (tokenizer, tokenizer_like_transformers):
        token_lists = [each.encode(m) for m in messages]
        assert sum(map(len, token_lists)) == CASES["messages"]["tokens"]
        assert ids_hash(token_lists) == CASES["messages"]["sha256_of_ids"]


def test_the_check_can_fail():
    """A tokenizer with one merge rule removed must fail the message check: the test above has teeth."""
    spec = json.loads((FIXTURES / "smollm2_tokenizer.json").read_text(encoding="utf-8"))
    broken = ByteLevelBPETokenizer.from_file(FIXTURES / "smollm2_tokenizer.json")
    pair = tuple(spec["model"]["merges"][200].split(" "))
    del broken.ranks[pair]
    messages = all_messages()
    assert ids_hash([broken.encode(m) for m in messages]) != CASES["messages"]["sha256_of_ids"]


def test_pieces_follow_gpt2_rules():
    split = PieceSplitter(split_digits=True).split
    assert split("Please pick up 12 boxes") == ["Please", " pick", " up", " ", "1", "2", " boxes"]
    assert split("we'll  go\n\nnow") == ["we", "'ll", " ", " go", "\n", "\n", "now"]
    assert PieceSplitter(split_digits=False).split("at 12:45") == ["at", " 12", ":", "45"]


def test_special_tokens_and_round_trip(tokenizer):
    assert tokenizer.encode("<|im_start|>user\n") == [1, 4093, 198]
    assert tokenizer.token_id("<|im_end|>") == 2
    text = "Giao 3 thùng 📦 đến Hà Nội<|im_end|>"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_a_tokenizer_without_special_tokens(tokenizer):
    """Gemini review, round 1: with no special tokens, the text was cut between every two characters."""
    plain = ByteLevelBPETokenizer(tokenizer.vocab, list(tokenizer.ranks), {})
    assert plain.encode("hello world") == tokenizer.encode("hello world") == [28120, 905]


def test_a_byte_level_step_without_its_pattern_is_refused(tmp_path):
    """Gemini review, round 2: "use_regex": false would have been ignored."""
    spec = json.loads((FIXTURES / "smollm2_tokenizer.json").read_text(encoding="utf-8"))
    spec["pre_tokenizer"]["pretokenizers"][-1]["use_regex"] = False
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError):
        ByteLevelBPETokenizer.from_file(tmp_path / "tokenizer.json")


def test_special_token_flags_it_cannot_follow_are_refused(tmp_path):
    """Gemini review, round 3: flags such as single_word were ignored."""
    spec = json.loads((FIXTURES / "smollm2_tokenizer.json").read_text(encoding="utf-8"))
    spec["added_tokens"][0]["single_word"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="not supported"):
        ByteLevelBPETokenizer.from_file(tmp_path / "tokenizer.json")


def test_bytes_missing_from_the_vocabulary_are_dropped_like_hugging_face(tokenizer):
    """Gemini review, round 6: SmolLM2's vocabulary lacks 21 of the 256 byte characters (for example the control
    byte 0x04), and encode() crashed on them. Hugging Face drops them, and their neighbours may then be joined
    ("!!" + "!!" -> "!!!!"). Recorded with Hugging Face's tokenizers 0.23.3."""
    expected = {"\x04": [], "a\x04b": [81, 82], "\U00040000": [218, 218, 218], "x\x13y z": [104, 105, 1892],
                "ok \x1d!": [2231, 5728], "\x06\x14\x16": [], "!!\x04!!": [36689], "..\x1d..": [5592],
                "  \x13  ": [216, 216, 256], "ab\x16cd": [369, 13133], "\x04\x04 hello": [33662],
                "12\x0645": [33, 34, 36, 37], "<|im_end|>\x04<|im_start|>": [2, 1], "--\x14--": [586],
                "\n\x1d\n": [198, 198], "pick\x13up 3 boxes": [18188, 1110, 216, 35, 10155]}
    assert {text: tokenizer.encode(text) for text in expected} == expected


def test_settings_that_this_tokenizer_does_not_copy_are_refused(tmp_path):
    """Gemini review, round 6: these settings change the token numbers or the decoded text in Hugging Face, but
    were silently ignored here."""
    original = json.loads((FIXTURES / "smollm2_tokenizer.json").read_text(encoding="utf-8"))
    changes = [("model", "unk_token", "<unk>"), ("model", "dropout", 0.1), ("model", "ignore_merges", True),
               ("model", "continuing_subword_prefix", "##"), ("model", "end_of_word_suffix", "</w>"),
               (None, "post_processor", {"type": "TemplateProcessing"}), (None, "decoder", None)]
    for part, key, value in changes:
        spec = json.loads(json.dumps(original))
        (spec[part] if part else spec)[key] = value
        (tmp_path / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            ByteLevelBPETokenizer.from_file(tmp_path / "tokenizer.json")


def test_the_tokenizer_of_the_release_models_loads(tmp_path, tokenizer):
    """The v0.1.0 release models' tokenizer.json was saved by transformers 5. Its post-processor is a template that
    is just the text itself, so it adds nothing. The round 6 check refused every post-processor, so the release
    models could not be loaded; the desk check of the NumPy version found it. A template that adds a start token
    is still refused."""
    original = json.loads((FIXTURES / "smollm2_tokenizer.json").read_text(encoding="utf-8"))
    just_the_text = {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                     "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                     "special_tokens": {}}  # copied from the release models' tokenizer.json
    with_a_start_token = {**just_the_text,
                          "single": [{"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                                     {"Sequence": {"id": "A", "type_id": 0}}],
                          "special_tokens": {"<|im_start|>": {"id": "<|im_start|>", "ids": [1],
                                                              "tokens": ["<|im_start|>"]}}}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({**original, "post_processor": just_the_text}), encoding="utf-8")
    assert ByteLevelBPETokenizer.from_file(path).encode("Pick up 3 boxes") == tokenizer.encode("Pick up 3 boxes")
    path.write_text(json.dumps({**original, "post_processor": with_a_start_token}), encoding="utf-8")
    with pytest.raises(ValueError, match="post_processor"):
        ByteLevelBPETokenizer.from_file(path)


def test_the_saved_bpe_result_cannot_be_changed_by_accident(tokenizer):
    """Gemini review, round 7: bpe() handed out its saved list itself, so changing that list changed every later
    encode() of the same piece."""
    with pytest.raises(AttributeError):
        tokenizer.bpe(" boxes").append("x")
    assert tokenizer.encode(" boxes") == [10155]
