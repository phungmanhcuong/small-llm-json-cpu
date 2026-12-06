"""Compare smalljson's tokenizer with Hugging Face's on random messy texts.

Needs transformers and tokenizers, which the project itself does not use. Run from the repo root:

    python tests/fixtures/recorders/fuzz_tokenizer.py <folder with tokenizer.json> . <seed> <count>

Run on 6 December 2026 with seed 1 and count 20000: 0 differences for both versions ("raw" and "auto",
see record_tokenizer_cases.py).
"""
import random
import sys

sys.path.insert(0, sys.argv[2])
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from smalljson.tokenizer import ByteLevelBPETokenizer

folder = sys.argv[1].rstrip("/") + "/"
raw, auto = Tokenizer.from_file(folder + "tokenizer.json"), AutoTokenizer.from_pretrained(folder)
ours = ByteLevelBPETokenizer.from_file(folder + "tokenizer.json")
ours_auto = ByteLevelBPETokenizer.from_file(folder + "tokenizer.json", split_digits=False)
pieces = (list("abcxyzABCXYZ.,:;!?-'\"()[]{}<>/\\|@#$%^&*_+=~`") + [" ", " ", " ", "  ", "\t", "\n", "\r", "\x0b", "\x0c", "\x1c", "\x1f", "\x85", "\xa0", "\u2028", "\u3000", "\u200b", "\u00ad"]
          + list("0123456789٣٤५६²³½¼Ⅻ①") + list("éüßøçñÉİıœ") + list("дЖщ東京駅北서울مرحباשלוםहिंदी") + ["\u0301", "\u0303", "\ufe0f"]
          + list("📦🚚👍🏽❤🇻🇳") + ["'s", "'S", "'ll", "'LL", "'re", "'ve", "'m", "'d", "'t", " 's", "n't"]
          + ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<repo_name>", "<|im_", "im_end|>"]
          + ["Please", " pick up", " boxes", " at", " 5 pm", " 12:45", " tomorrow", " ASAP", "quarter to"])
rng = random.Random(int(sys.argv[3]))
bad = {"raw": [], "auto": []}
count = int(sys.argv[4])
for _ in range(count):
    text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 25)))
    if ours.encode(text) != raw.encode(text, add_special_tokens=False).ids:
        bad["raw"].append(text)
    if ours_auto.encode(text) != auto(text, add_special_tokens=False)["input_ids"]:
        bad["auto"].append(text)
for name, texts in bad.items():
    print(f"{name}: {len(texts)} of {count} differ", [t for t in texts[:5]])
