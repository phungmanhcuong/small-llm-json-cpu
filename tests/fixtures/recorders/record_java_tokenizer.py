"""Record the Python tokenizer on characters of every Unicode group, so the Java version can be checked against it.

    python tests/fixtures/recorders/record_java_tokenizer.py     (from the repo root)

Writes tests/fixtures/java/tokenizer_extra.json. The Hugging Face cases (tokenizer_cases.json) have few characters
outside plain text, so these short texts put one character of each Unicode group (letters, marks, numbers,
punctuation, symbols, spaces, control and format characters, some outside the Basic Multilingual Plane) next to
letters, digits, spaces and an apostrophe. For each text: the token numbers with the digit step (the file's
setting) and without it, and the text decoded back.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from smalljson.tokenizer import ByteLevelBPETokenizer  # after the line above: needs the repo root on the path

CHARACTERS = {  # Unicode group: examples
    "Lu": "AЖ", "Ll": "aж", "Lt": chr(0x1C5), "Lm": chr(0x2B0) + chr(0x30FC) + chr(0x3005), "Lo": "中א" + chr(0x20000),
    "Mn": chr(0x301), "Mc": chr(0x903), "Me": chr(0x20DD),
    "Nd": chr(0x663) + chr(0xFF13) + chr(0x1D7CE), "Nl": chr(0x2167), "No": chr(0xB2) + chr(0xBD),
    "Pc": "_" + chr(0x203F), "Pd": "-" + chr(0x2013), "Ps": "(", "Pe": ")", "Pi": chr(0xAB), "Pf": chr(0xBB),
    "Po": "!'", "Sm": "+" + chr(0x2264), "Sc": "$" + chr(0x20AC), "Sk": "^" + chr(0x2DC), "So": chr(0xA9) + chr(0x1F4E6),
    "Zs": " " + chr(0xA0) + chr(0x3000), "Zl": chr(0x2028), "Zp": chr(0x2029),
    "Cc": "\t\n" + chr(0x1C) + chr(0x85), "Cf": chr(0x200D) + chr(0xAD), "Co": chr(0xE000),
}
SHAPES = ("a{c}b", " {c}{c}", "x {c}1", "{c}'s", "1{c}2", "{c} {c}", "{c}\n\n{c}", "ok{c}  {c}x")


def main():
    with_digits = ByteLevelBPETokenizer.from_file(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json")
    without = ByteLevelBPETokenizer.from_file(ROOT / "tests" / "fixtures" / "smollm2_tokenizer.json",
                                              split_digits=False)
    cases = []
    for group, characters in CHARACTERS.items():
        for character in characters:
            for shape in SHAPES:
                text = shape.format(c=character)
                ids = with_digits.encode(text)
                cases.append({"group": group, "text": text, "ids": ids, "ids_without_digit_step": without.encode(text),
                              "pieces": with_digits.splitter.split(text), "decoded": with_digits.decode(ids)})
    out = ROOT / "tests" / "fixtures" / "java" / "tokenizer_extra.json"
    out.write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} texts")


if __name__ == "__main__":
    main()
