#!/usr/bin/env python3
"""Write the practice data: short delivery requests and the JSON answer for each one.

    python3 make_data.py data            # writes data/train.jsonl, data/test_same.jsonl, data/test_new.jsonl

Code writes everything, the messages and the answers. Because the code picks the answer first and then
writes a message that says it, every answer is right by construction.

Three files:
  train.jsonl      what the model learns from
  test_same.jsonl  new messages built from the same sentence patterns and place names as the training data
  test_new.jsonl   sentence patterns and place names that never appear in the training data

One JSON object per line: {"message": "...", "answer": {...}}.
"""
import argparse
import json
import random
from pathlib import Path

ACTIONS = {
    "pickup": ["pick up", "collect", "come and get", "grab"],
    "delivery": ["deliver", "drop off", "bring", "send over"],
    "return": ["return", "send back", "take back"],
    "cancel": ["cancel the pickup of", "cancel the delivery of", "call off the order of"],
}
PLACE_WORDS = {"pickup": ["from", "at"], "delivery": ["to", "at"], "return": ["to", "from"], "cancel": ["at", "for"]}
ITEMS = {"box": "boxes", "envelope": "envelopes", "parcel": "parcels", "bag": "bags", "pallet": "pallets"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "today", "tomorrow"]
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]

TRAIN_PLACES = [
    "North Gate", "Pine Road", "Harbour Street", "Mill Lane", "Station Square", "Lake View", "Oak Avenue",
    "Bridge Road", "Market Hall", "River Park", "Hill Street", "Garden Court", "Kings Yard", "Elm Close",
    "Victoria Dock", "Cedar Point", "Fox Lane", "Rose Terrace", "Maple Drive", "Quarry Road", "Willow Walk",
    "Ash Grove", "Bay Road", "Castle Street",
]
NEW_PLACES = ["Kestrel Way", "Lantern Lane", "Marsh Road", "Nettle Street", "Orchard Rise", "Pebble Wharf"]
# Parts for made-up place names (training only). None of these words is in NEW_PLACES.
NAME_WORDS = ["Copper", "Falcon", "Meadow", "Thistle", "Beacon", "Harvest", "Silver", "Hazel", "Sparrow",
              "Bramble", "Clover", "Primrose", "Raven", "Saffron", "Tinker", "Walnut", "Amber", "Birch",
              "Crystal", "Daisy", "Ember", "Frost", "Granite", "Juniper"]
NAME_STARTS = ["Tal", "Mir", "Quen", "Bram", "Cor", "Dun", "Fel", "Gar", "Hol", "Jen", "Kel", "Lor", "Pel",
               "Ros", "Sal", "Tor", "Vel", "Wen", "Yar", "Zan", "Bel", "Cal", "Dor", "Fen"]
NAME_ENDS = ["ver", "by", "ton", "wick", "ford", "ley", "mere", "ham", "dale", "worth", "stead", "more", "field",
             "brook", "bury", "well"]
STREET_WORDS = ["Road", "Lane", "Street", "Way", "Close", "Rise", "Wharf", "Court", "Avenue", "Square", "Park",
                "Hill", "Gate", "Dock", "Yard", "Terrace", "Drive", "Grove", "Walk", "Point", "View", "Row",
                "Place", "Crescent"]

# Sentence patterns. {Act} with a capital letter means "start this phrase with a capital".
TRAIN_PATTERNS = [
    "Please {act} {qty} {item} {place} {day} {time}.",
    "Can you {act} {qty} {item} {place} {day} {time}?",
    "Could you {act} {qty} {item} {place} {time} {day}?",
    "{Day} {time}: {act} {qty} {item} {place}.",
    "{Act} {qty} {item} {place} {day} {time}, please.",
    "We'd like you to {act} {qty} {item} {place} {day} {time}.",
    "Need you to {act} {qty} {item} {place} {day} {time}.",
    "Please {act} {qty} {item} {day} {time} {place}.",
    "{Time} {day}, please {act} {qty} {item} {place}.",
    "Can someone {act} {qty} {item} {place}? {Day} {time} is best.",
    "Request: {act} {qty} {item} {place}, {day}, {time}.",
    "I'd like to ask you to {act} {qty} {item} {place} {day} {time}.",
    "Is it possible to {act} {qty} {item} {place} {day} {time}?",
    "Kindly {act} {qty} {item} {place} {time} {day}.",
    "{Day}, {time}. Please {act} {qty} {item} {place}.",
    "Can we get someone to {act} {qty} {item} {place} {day} {time}?",
    "Please arrange to {act} {qty} {item} {place} {day} {time}.",
    "Quick one: {act} {qty} {item} {place} {day} {time}.",
    "Would you {act} {qty} {item} {place} {day} {time}?",
    "We need to {act} {qty} {item} {place} {day} {time}.",
    "Please {act} {qty} {item} {place}. Time: {day} {time}.",
    "{Act} {qty} {item} {place} {time} {day}.",
    "Team, {act} {qty} {item} {place} {day} {time} please.",
    "Our office needs you to {act} {qty} {item} {place} {day} {time}.",
]
NEW_PATTERNS = [
    "Could somebody please {act} {qty} {item} {place}, ideally {day} {time}?",
    "Plan for {day} {time}: {act} {qty} {item} {place}.",
    "Just checking you can {act} {qty} {item} {place} {day} {time}.",
    "Let's {act} {qty} {item} {place} {day} {time}.",
    "Note for the driver: {act} {qty} {item} {place} {time} {day}.",
    "For {day} {time}, we need you to {act} {qty} {item} {place}.",
    "Booking request: {act} {qty} {item} {place}; {day}; {time}.",
    "Any chance you could {act} {qty} {item} {place} {day} {time}?",
]
GREETINGS = ["", "", "Hi! ", "Hello team. ", "Hey there. ", "Good morning. "]
URGENT = [" It's urgent.", " ASAP please.", " Please do it as soon as possible.", " Right away please.",
          " This is urgent."]
NOT_URGENT = ["", "", "", " No rush."]
THANKS = ["", "", " Thanks!", " Thank you.", " Cheers."]


def period(hour):
    return "in the morning" if hour < 12 else ("in the afternoon" if hour < 17 else "in the evening")


def time_phrases(hour, minute):
    """Every way a message may say the 24-hour time hour:minute."""
    h12 = hour % 12 or 12
    ampm = "am" if hour < 12 else "pm"
    out = [f"{hour:02d}:{minute:02d}"]
    if minute == 0:
        out += [f"{h12} {ampm}", f"{h12}{ampm}"]
        out += ["noon", "midday"] if hour == 12 else [f"{h12} o'clock {period(hour)}"]
    else:
        out += [f"{h12}:{minute:02d} {ampm}", f"{h12}:{minute:02d}{ampm}"]
    if minute == 15:
        out.append(f"quarter past {h12} {period(hour)}")
    if minute == 30:
        out.append(f"half past {h12} {period(hour)}")
    if minute == 45 and hour + 1 != 12:
        out.append(f"quarter to {(hour + 1) % 12 or 12} {period(hour + 1)}")
    return out


def quantity_phrases(number):
    out = [str(number), NUMBER_WORDS[number]]
    if number == 12:
        out.append("a dozen")
    if number == 1:
        out += ["a", "a single"]
    return out


def day_phrases(day):
    if day == "today":
        return ["today", "later today"]
    if day == "tomorrow":
        return ["tomorrow", "tmrw"]
    return [f"on {day}", f"this {day}", day, f"on {day[:3]}"]


def capital(text):
    return text[:1].upper() + text[1:]


def made_up_place(rng):
    """A place name the model has never seen, so it must learn to copy names, not memorise them."""
    while True:
        first = (rng.choice(NAME_WORDS) if rng.random() < 0.5
                 else rng.choice(NAME_STARTS) + rng.choice(NAME_ENDS))
        name = f"{first} {rng.choice(STREET_WORDS)}"
        if name not in NEW_PLACES and name not in TRAIN_PLACES:
            return name


def example(rng, patterns, places, varied=0.0, quarter_to=0.0):
    """Pick an answer first, then write one message that says exactly that answer.

    varied: share of messages with a made-up place name. quarter_to: share of messages whose time
    is said as "quarter to ...". Both are 0 for the shipped files, which keeps their bytes unchanged.
    """
    action = rng.choice(list(ACTIONS))
    item = rng.choice(list(ITEMS))
    number = rng.randint(1, 20)
    day = rng.choice(DAYS)
    quarter = bool(quarter_to) and rng.random() < quarter_to
    if quarter:  # "quarter to X" is 45 minutes past the hour before X, the slip run 1 made most
        hour, minute = rng.choice([h for h in range(8, 20) if h != 11]), 45
    else:
        hour, minute = rng.randint(8, 19), rng.choice([0, 15, 30, 45])
    place = made_up_place(rng) if varied and rng.random() < varied else rng.choice(places)
    urgent = rng.random() < 0.3
    times = time_phrases(hour, minute)
    words = {
        "act": rng.choice(ACTIONS[action]),
        "qty": rng.choice(quantity_phrases(number)),
        "item": item if number == 1 else ITEMS[item],
        "place": f"{rng.choice(PLACE_WORDS[action])} {place}",
        "day": rng.choice(day_phrases(day)),
        "time": "at " + (next(t for t in times if t.startswith("quarter to")) if quarter else rng.choice(times)),
    }
    words.update({capital(key): capital(value) for key, value in list(words.items())})
    body = rng.choice(patterns).format(**words)
    message = (rng.choice(GREETINGS) + body + rng.choice(URGENT if urgent else NOT_URGENT)
               + rng.choice(THANKS))
    if rng.random() < 0.15:
        message = message.lower()  # people often type in lower case
    elif rng.random() < 0.1:
        message = message.rstrip(".")
    answer = {"action": action, "item": item, "quantity": number, "day": day,
              "time": f"{hour:02d}:{minute:02d}", "place": place, "urgent": urgent}
    return {"message": message, "answer": answer}


def same_text(message):
    """The form used to decide whether two messages are the same: lower case, no end punctuation."""
    return message.lower().strip().rstrip(".!?")


def build(rng, count, patterns, places, taken, varied=0.0, quarter_to=0.0):
    rows = []
    while len(rows) < count:
        row = example(rng, patterns, places, varied, quarter_to)
        key = same_text(row["message"])
        if key not in taken:  # no message appears twice in any file, even in another case or without the end period
            taken.add(key)
            rows.append(row)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("out", nargs="?", default="data")
    cli.add_argument("--train", type=int, default=3000)
    cli.add_argument("--test", type=int, default=200, help="rows in each test file")
    cli.add_argument("--seed", type=int, default=20261206)
    cli.add_argument("--train-only", action="store_true", help="write only train.jsonl (keeps the test files)")
    cli.add_argument("--varied-places", type=float, default=0.0, help="share of training rows with a made-up place")
    cli.add_argument("--quarter-to", type=float, default=0.0, help="share of training rows with a 'quarter to' time")
    cli.add_argument("--avoid", nargs="*", default=[], help="files whose messages must not appear in training")
    options = cli.parse_args()
    if options.train_only and not options.avoid:
        cli.error("--train-only needs --avoid with the test files, so no test message can reach training")

    rng, taken = random.Random(options.seed), set()
    for path in options.avoid:  # never train on a test message
        with open(path) as stream:
            taken |= {same_text(json.loads(line)["message"]) for line in stream}
    files = {"train": build(rng, options.train, TRAIN_PATTERNS, TRAIN_PLACES, taken,
                            options.varied_places, options.quarter_to)}
    if not options.train_only:
        files["test_same"] = build(rng, options.test, TRAIN_PATTERNS, TRAIN_PLACES, taken)
        files["test_new"] = build(rng, options.test, NEW_PATTERNS, NEW_PLACES, taken)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        with open(out / f"{name}.jsonl", "w") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        print(f"{out / name}.jsonl: {len(rows)} rows")


if __name__ == "__main__":
    main()
