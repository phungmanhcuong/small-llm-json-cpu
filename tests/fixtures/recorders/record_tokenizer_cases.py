"""Record what the real SmolLM2 tokenizer does with many texts, in two versions:

  raw   the tokenizers library reading tokenizer.json as written (every digit is split off first)
  auto  transformers 5 AutoTokenizer, which builds a GPT2Tokenizer and drops the digit step

The project's own tokenizer (smalljson/parts/tokenizer/tokenizer.py) must match both: "raw" with the file's settings, "auto" with
split_digits=False. Needs transformers and tokenizers, which the project itself does not use. Build data/ first (python make_data.py data), then from the repo root:

    python tests/fixtures/recorders/record_tokenizer_cases.py <folder with tokenizer.json> . tests/fixtures/tokenizer_cases.json
"""
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

folder, repo, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tok = AutoTokenizer.from_pretrained(folder)
raw = Tokenizer.from_file(str(folder / "tokenizer.json"))

TRICKY = [
    "", " ", "  ", "\n", "\n\n", "\t", " \t\n ", "a", " a", "a ", "a  b", "a\tb", "line1\nline2\n\n", "  leading", "trailing  ",
    "it's", "it 's", "IT'S", "we'll", "I'd", "don't", "they're", "you've", "I'm", "rock'n'roll", "'s", "''", "'", "' s",
    "12", "123", "1234567890", "12:45", "12:45pm", "5 pm", "17:30", "1,234.56", "2026-12-06", "+84 912 345 678", "3x", "x3", "abc123def",
    "0.5", "1/2", "½", "Ⅻ", "٣", "௫", "²", "3²", "$5", "€10", "£7.50", "¥100", "100%", "#1", "@home",
    "café", "naïve", "Zürich", "Straße", "ÉCOLE", "garçon", "Ørsted", "İstanbul", "ﬁne",
    "Giao 3 thùng đến Hà Nội lúc 5 giờ chiều", "Nhận 12 kiện hàng ở Đà Nẵng ngày mai", "Trả lại 2 túi, gấp!",
    "東京駅で3箱", "北京 12 个包裹", "서울 5시", "Москва 10 коробок", "مرحبا ٣ صناديق", "שלום", "हिंदी 5",
    "📦 x3", "📦📦📦", "🚚💨", "👍🏽", "❤️", "a📦b", "🇻🇳",
    "!!!", "...", "?!", "—", "–", "-", "--", "\"quoted\"", "'single'", "(a)", "[b]", "{c}", "<d>", "a/b\\c", "e&f", "g|h", "~`^",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "text <|im_end|> more", "<|im_start|>user\nhi<|im_end|>", "<|im_start", "im_end|>",
    "<repo_name>", "<file_sep>x", "a<filename>b",
    "Please pick up 3 boxes from North Gate tomorrow at 5 pm.", "PICK UP 3 BOXES", "pick   up\t3 boxes", "pick-up", "drop off",
    "quarter to 2 in the afternoon", "half past 7", "a dozen", "tmrw", "ASAP!!", "No rush.", "Thx :)", ":-)", "<3",
    "\u00a0nbsp", "zero\u200bwidth", "soft\u00adhyphen", "tab\u000bvt", "cr\rlf", "\u2028sep", "e\u0301", "n\u0303",
]


def ids(text):
    return tok(text, add_special_tokens=False)["input_ids"]


def raw_ids(text):
    return raw.encode(text, add_special_tokens=False).ids


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


rows = read(repo / "data/train.jsonl") + read(repo / "data/test_same.jsonl") + read(repo / "data/test_new.jsonl")
rows += read(repo / "gemini/gemini_train.jsonl") + read(repo / "gemini/gemini_test.jsonl")
messages = [row["message"] for row in rows]
message_ids = [ids(m) for m in messages]
message_raw_ids = [raw_ids(m) for m in messages]
prompt_cases = []
for row in rows[:120] + rows[-80:]:
    answer = json.dumps(row["answer"], separators=(",", ":"))
    text = f"<|im_start|>user\nTurn this request into JSON: {row['message']}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>"
    prompt_cases.append({"text": text, "ids": ids(text), "raw_ids": raw_ids(text)})
fixture = {
    "source": "transformers AutoTokenizer on HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "tricky": [{"text": t, "ids": ids(t), "decoded": tok.decode(ids(t)), "raw_ids": raw_ids(t),
                "raw_decoded": raw.decode(raw_ids(t), skip_special_tokens=False)} for t in TRICKY],
    "prompts": prompt_cases,
    "messages": {"count": len(messages), "tokens": sum(map(len, message_ids)),
                 "sha256_of_ids": hashlib.sha256(json.dumps(message_ids).encode()).hexdigest(),
                 "raw_same_as_auto": message_raw_ids == message_ids},
}
out.write_text(json.dumps(fixture, ensure_ascii=False, indent=0) + "\n")
differ = [c["text"] for c in fixture["tricky"] if c["ids"] != c["raw_ids"]]
print(f"{out}: {len(TRICKY)} tricky strings, {len(prompt_cases)} prompts, {len(messages)} messages "
      f"({fixture['messages']['tokens']} tokens); raw differs from auto on {differ}; on the messages raw == auto: "
      f"{fixture['messages']['raw_same_as_auto']}")
