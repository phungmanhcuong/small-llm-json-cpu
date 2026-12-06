"""Record what Python does, so the Java version can be checked against it (tests/fixtures/java/).

    python tests/fixtures/recorders/record_java_fixtures.py

Writes five files, made with the Python standard library only:
    python_random.json  random.Random(seed): the results of random(), choice() and shuffle() in a fixed order
    json_cases.json     values and the exact text json.dumps gives for them: default, compact and indent=1
    float_repr.json     floats and their repr(), the shortest text that reads back as the same float
    utf8_replace.json   broken UTF-8 bytes and the text bytes.decode("utf-8", errors="replace") makes of them
    formats.json        numbers as Python's f-strings show them: {:.1f}, {:.2f}, {:.0%}, {:.1%}, {:g}
"""
import json
import math
import random
import struct
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "java"

SEEDS = [0, 1, 7, 1206, 2 ** 40 + 12345, 123456789012345678901234567890]
# The order of calls replayed for every seed: ("random",), ("choice", n) picks from range(n), ("shuffle", n) shuffles
# list(range(n)). These are the only calls the data code and the batcher make.
CALLS = ([("random",), ("choice", 7), ("choice", 100), ("random",), ("choice", 1), ("shuffle", 20), ("choice", 3000)]
         + [("choice", n) for n in (2, 3, 5, 10, 31, 64, 65, 1000, 3400)] + [("random",)] * 3 + [("shuffle", 7)])


def random_cases():
    cases = []
    for seed in SEEDS:
        rng, results = random.Random(seed), []
        for call in CALLS:
            if call[0] == "random":
                results.append(rng.random())
            elif call[0] == "choice":
                results.append(rng.choice(range(call[1])))
            else:
                order = list(range(call[1]))
                rng.shuffle(order)
                results.append(order)
        cases.append({"seed": str(seed), "results": results})
    return {"calls": [list(call) for call in CALLS], "cases": cases}


def json_cases():
    values = [
        {"message": "Pick up 3 boxes", "answer": {"action": "pickup", "quantity": 3, "urgent": True, "note": None}},
        ["café", "naïve ☃", "emoji 😀", "tab\tnew\nline", "quote \" back \\ slash", "\x00\x1f\x7f",
         chr(0x2028) + chr(0x2029)],  # two invisible line-break characters
        {"floats": [0.1, 1e-05, 1e16, 123.0, 0.0002, 1.5e300, -0.0, 5e-324, 0.955, 3.66, 2.5e-07, 1234567.125]},
        {"ints": [0, -1, 2 ** 53 + 1, -(2 ** 63), 10 ** 30], "empty_list": [], "empty_dict": {}, "nested": [[], [{}]]},
        "plain text",
        12,
        -3.5,
        False,
    ]
    cases = []
    for value in values:
        cases.append({"value": value, "default": json.dumps(value), "compact": json.dumps(value, separators=(",", ":")),
                      "indent1": json.dumps(value, indent=1)})
    return cases


def float_cases():
    rng = random.Random(42)
    floats = [0.1, 0.2, 0.3, 1 / 3, 2 / 3, 1e-4, 1e-05, 9.999999e-05, 1e15, 1e16, 1.2345e16, 123456789.0, 2.0 ** -1074,
              1.7976931348623157e308, 0.955, 3.66, 4.45, 5.46, 0.0002, 2e-4 * 0.966, -1.5, 100.0, 1e22, 1e21, 0.5]
    for _ in range(600):  # random bit patterns: every size from tiny to huge
        bits = rng.getrandbits(64)
        value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if math.isfinite(value):  # skips NaN and the infinities
            floats.append(value)
    for _ in range(300):  # numbers of the sizes a run record holds
        floats.append(rng.uniform(-10, 10) * 10 ** rng.randint(-8, 6))
    return [repr(value) for value in floats]


def utf8_cases():
    """Broken UTF-8 bytes and the text Python makes of them with errors="replace" (how a tokenizer decodes the
    bytes of a model's tokens). Each case: the bytes as hex, and the text."""
    samples = ["41", "c3a9", "e282ac", "f09f93a6", "c3", "e282", "f09f93", "80", "bf41", "c0af", "c180", "e08080",
               "eda080", "edbfbf", "f4908080", "f8888080", "fe", "ff41", "e2e282ac", "f09f41", "c328", "e28228",
               "f0288c28", "41c3a9e282f09f93a6", "ef bb bf 41".replace(" ", ""), "00", "7f", "c2a0", "eda080edb080"]
    rng = random.Random(5)
    for _ in range(300):  # random short byte strings, mostly broken
        samples.append(bytes(rng.choice((0x41, 0x80, 0xbf, 0xc2, 0xc3, 0xe0, 0xe2, 0xed, 0xf0, 0xf4, 0xf5, 0xff, 0xa0,
                                         0x9f)) for _ in range(rng.randint(1, 8))).hex())
    return [{"hex": sample, "text": bytes.fromhex(sample).decode("utf-8", errors="replace")} for sample in samples]


def format_cases():
    """Numbers and how Python's f-strings show them: {:.1f}, {:.2f}, {:.0%}, {:.1%} and {:g} (the README table,
    the charts and the console lines use these). Ties such as 0.125 and 94.5 are included: Python rounds them to the
    even digit."""
    rng = random.Random(9)
    values = [0.125, 0.375, 94.5, 95.5, 0.945, 0.955, 2.5, 3.5, -0.04, 0.0, -0.0, 1e-05, 0.0001, 123456.0, 1234567.0,
              999999.5, 0.1, 1.9683, 0.0735, 2.0, 0.966, 1e16, 5e-324, 1.5e300, 12.25, 0.005, 0.015, 0.025]
    values += [rng.uniform(0, 1) for _ in range(150)] + [round(rng.uniform(0, 3), 4) for _ in range(150)]
    values += [rng.uniform(-1e6, 1e6) * 10 ** rng.randint(-9, 3) for _ in range(100)]
    return [{"value": v, ".1f": f"{v:.1f}", ".2f": f"{v:.2f}", ".0%": f"{v:.0%}", ".1%": f"{v:.1%}", "g": f"{v:g}"}
            for v in values]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "formats.json").write_text(json.dumps(format_cases(), indent=1) + "\n", encoding="utf-8")
    (OUT / "utf8_replace.json").write_text(json.dumps(utf8_cases(), indent=1) + "\n", encoding="utf-8")
    (OUT / "python_random.json").write_text(json.dumps(random_cases()) + "\n", encoding="utf-8")
    (OUT / "json_cases.json").write_text(json.dumps(json_cases(), indent=1) + "\n", encoding="utf-8")
    (OUT / "float_repr.json").write_text(json.dumps({"python": sys.version.split()[0], "repr": float_cases()},
                                                    indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
