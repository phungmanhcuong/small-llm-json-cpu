#!/usr/bin/env python3
"""Messages written by Gemini, with answers picked and checked by code.

    python3 gemini_data.py prompts OUT_DIR --sends 6 --per-send 100
        Picks the answers, then writes one prompt file per send and answers.jsonl.
    python3 gemini_data.py check OUT_DIR REPLY.md ... --train-sends 4
        Reads Gemini's replies, keeps only messages that really say their answer,
        and writes gemini_train.jsonl (from the first sends) and gemini_test.jsonl (from the rest).

Gemini only writes the wording. The answer for each message was chosen by code before Gemini saw it,
and a message is kept only if code can find every fact of its answer in the text.
"""
import argparse
import json
import random
import re
from pathlib import Path

import make_data as md
from common import FIELDS

HEAD = """JOB {key}.
Independent task: ignore all earlier messages and chats.
Write realistic short messages that customers might send to a courier company. Each line below gives an id
and the facts that one message must state. Write exactly one message per id.
Rules:
- State every fact and nothing that contradicts it: the action (pickup, delivery, return or cancel), how many
  items and what kind, the day, the time, the place, and whether it is urgent.
- Copy the place name exactly as given.
- Write the number as digits or as a word; for 12 you may also write "a dozen".
- Say the time the way people do: "17:30", "5:30 pm", "5:30pm", "half past 5 in the evening", "quarter to 6
  in the evening", "quarter past 9 in the morning", "noon". Unless you use 24-hour time, make it clear whether
  it is morning, afternoon or evening.
- Say the day as a weekday name (or its 3-letter short form), "today" or "tomorrow". Mention no other day.
- If urgent is true, say so plainly ("urgent", "ASAP", "as soon as possible", "right away"). If urgent is
  false, use none of those words.
- Vary the style a lot: casual or formal, short or long, different word order, with or without a greeting,
  some in lower case, some small typos in other words (never in the place, number, day or time).
- At most 35 words per message.
Output: one fenced code block and nothing else. Each line: the id, a TAB, the message. Keep the ids in order.

The facts:
"""

ACTION_WORDS = {  # words that show each action; "return" is checked before "delivery" ("send back")
    "cancel": ["cancel", "cancelled", "canceled", "cancelling", "call off", "scrap", "no longer need",
               "don't need", "do not need"],
    "return": ["return", "returned", "returning", "returns", "send back", "send them back", "send it back",
               "sent back", "take back", "bring back", "ship back"],
    "pickup": ["pick up", "picked up", "picking up", "pick-up", "pickup", "pick them up", "pick it up", "collect",
               "collected", "collecting", "collection", "come get", "come and get", "grab", "fetch"],
    "delivery": ["deliver", "delivered", "delivering", "delivery", "drop off", "dropped off", "drop-off", "bring",
                 "send over", "send", "sent", "ship", "shipped"],
}
URGENT_WORDS = ["urgent", "asap", "as soon as possible", "right away", "immediately", "a.s.a.p"]


def pick_answers(rng, count):
    rows = []
    for _ in range(count):
        hour, minute = rng.randint(8, 19), rng.choice([0, 15, 30, 45])
        rows.append({"action": rng.choice(list(md.ACTIONS)), "item": rng.choice(list(md.ITEMS)),
                     "quantity": rng.randint(1, 20), "day": rng.choice(md.DAYS),
                     "time": f"{hour:02d}:{minute:02d}", "place": rng.choice(md.TRAIN_PLACES),
                     "urgent": rng.random() < 0.3})
    return rows


def has(text, phrase):
    return re.search(r"(?<![\w])" + re.escape(phrase.lower()) + r"(?![\w])", text) is not None


def time_forms(hour, minute):
    forms = set(md.time_phrases(hour, minute))
    h12, ampm = hour % 12 or 12, ("am" if hour < 12 else "pm")
    dotted = "a.m." if hour < 12 else "p.m."
    clocks = [f"{h12}:{minute:02d}"] + ([f"{h12}"] if minute == 0 else [])  # "4:00 pm" and "4 pm"
    for clock in clocks:
        forms |= {f"{clock} {ampm}", f"{clock}{ampm}", f"{clock} {dotted}", f"{clock}{dotted}",
                  f"{clock} {md.period(hour)}"}
    forms.add(f"{hour}:{minute:02d}")
    if minute == 45 and hour + 1 != 12:  # 16:45 is "quarter to 5" in the afternoon or in the evening
        forms.add(f"quarter to {(hour + 1) % 12 or 12} {md.period(hour)}")
    return {form.lower() for form in forms}


def problems(message, answer):
    """Why this message does not say exactly its answer (empty list = it does)."""
    text = message.lower()
    out = []
    if answer["place"].lower() not in text:
        out.append("place")
    nouns = [answer["item"], md.ITEMS[answer["item"]]]
    numbers = md.quantity_phrases(answer["quantity"])
    if not any(re.search(r"(?<![\w])" + re.escape(n.lower()) + r"(?:\s+\S+){0,2}?\s+" + noun + r"(?![\w])", text)
               for n in numbers for noun in nouns):
        out.append("quantity")
    hour, minute = map(int, answer["time"].split(":"))
    if not any(has(text, form) for form in time_forms(hour, minute)):
        out.append("time")
    day_words = {d: ([d.lower(), d[:3].lower()] if d not in ("today", "tomorrow") else
                     (["today"] if d == "today" else ["tomorrow", "tmrw", "tmr"])) for d in md.DAYS}
    said = {d for d, words in day_words.items() if any(has(text, w) for w in words)}
    if said != {answer["day"]}:
        out.append("day")
    for action in ("cancel", "return", "pickup", "delivery"):  # the first action found counts
        if any(has(text, w) for w in ACTION_WORDS[action]):
            if action != answer["action"]:
                out.append("action")
            break
    else:
        out.append("action")
    urgent = any(has(text, w) for w in URGENT_WORDS)
    if urgent != answer["urgent"]:
        out.append("urgent")
    return out


def write_prompts(options):
    out = Path(options.out)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    rng = random.Random(options.seed)
    answers = []
    for send in range(1, options.sends + 1):
        account = (send - 1) % 2
        key = f"slj_r1_data{send}_u{account}"
        rows = pick_answers(rng, options.per_send)
        lines = []
        for i, answer in enumerate(rows, 1):
            ident = f"g{send}_{i:03d}"
            answers.append({"id": ident, "send": send, "answer": answer})
            facts = {k: answer[k] for k in FIELDS}
            lines.append(f"{ident}\t{json.dumps(facts)}")
        (out / "prompts" / f"{key}.md").write_text(HEAD.format(key=key) + "\n".join(lines) + "\n")
        print(f"{account}:prompts/{key}.md")
    with open(out / "answers.jsonl", "w") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in answers)


def check(options):
    out = Path(options.out)
    with open(out / "answers.jsonl") as stream:
        answers = {row["id"]: row for row in map(json.loads, stream)}
    kept = {"train": [], "test": []}
    report = {"replies": 0, "lines": 0, "kept": 0, "missing": 0, "dropped": {}}
    seen = set()
    for reply in options.replies:
        report["replies"] += 1
        for line in Path(reply).read_text().splitlines():
            match = re.match(r"^\s*(g\d+_\d{3})\s*\t\s*(.+?)\s*$", line)
            if not match or match.group(1) not in answers or match.group(1) in seen:
                continue
            seen.add(match.group(1))
            report["lines"] += 1
            row = answers[match.group(1)]
            wrong = problems(match.group(2), row["answer"])
            for reason in wrong:
                report["dropped"][reason] = report["dropped"].get(reason, 0) + 1
            if not wrong:
                split = "train" if row["send"] <= options.train_sends else "test"
                kept[split].append({"message": match.group(2), "answer": row["answer"], "id": row["id"]})
    report["kept"] = sum(len(rows) for rows in kept.values())
    report["missing"] = len(answers) - report["lines"]
    for split, rows in kept.items():
        with open(Path(options.data) / f"gemini_{split}.jsonl", "w") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        report[f"gemini_{split}"] = len(rows)
    print(json.dumps(report, indent=1))


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("out")
    p.add_argument("--sends", type=int, default=6)
    p.add_argument("--per-send", type=int, default=100)
    p.add_argument("--seed", type=int, default=1206)
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("replies", nargs="+")
    c.add_argument("--train-sends", type=int, default=4)
    c.add_argument("--data", default="data")
    options = cli.parse_args()
    write_prompts(options) if options.command == "prompts" else check(options)


if __name__ == "__main__":
    main()
