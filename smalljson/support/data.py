"""The practice data. Code picks a right answer first, then writes a message that says it, so every answer is right
by construction.

    AnswerSampler   step 1: pick a random answer
    MessageWriter   step 2: write one message that says exactly that answer
    DatasetBuilder  repeat both steps, drop repeated messages, make the three files
    JsonlFile       read and write a data file (one JSON object per line)
"""
import json
import random
from pathlib import Path
from typing import NamedTuple

from smalljson.parts.data.task import ACTIONS, DAYS, HOURS, ITEMS, MINUTES, QUANTITIES, URGENT_SHARE, Answer, Example
from smalljson.support.phrasing import Phrasebook

TRAIN_PLACES = (
    "North Gate", "Pine Road", "Harbour Street", "Mill Lane", "Station Square", "Lake View", "Oak Avenue",
    "Bridge Road", "Market Hall", "River Park", "Hill Street", "Garden Court", "Kings Yard", "Elm Close",
    "Victoria Dock", "Cedar Point", "Fox Lane", "Rose Terrace", "Maple Drive", "Quarry Road", "Willow Walk",
    "Ash Grove", "Bay Road", "Castle Street",
)
NEW_PLACES = ("Kestrel Way", "Lantern Lane", "Marsh Road", "Nettle Street", "Orchard Rise", "Pebble Wharf")

# Sentence patterns. {Act} with a capital letter means "start this phrase with a capital".
TRAIN_PATTERNS = (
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
)
NEW_PATTERNS = (
    "Could somebody please {act} {qty} {item} {place}, ideally {day} {time}?",
    "Plan for {day} {time}: {act} {qty} {item} {place}.",
    "Just checking you can {act} {qty} {item} {place} {day} {time}.",
    "Let's {act} {qty} {item} {place} {day} {time}.",
    "Note for the driver: {act} {qty} {item} {place} {time} {day}.",
    "For {day} {time}, we need you to {act} {qty} {item} {place}.",
    "Booking request: {act} {qty} {item} {place}; {day}; {time}.",
    "Any chance you could {act} {qty} {item} {place} {day} {time}?",
)


class SampledAnswer(NamedTuple):
    """An answer, and whether its time must be said as "quarter to ..." (step 2 needs to know)."""

    answer: Answer
    quarter_to: bool


class AnswerSampler:
    """Step 1: pick a random answer.

    varied: the share of answers with a made-up place name. quarter_to: the share of answers whose time will be
    said as "quarter to ...". Both are 0 for the shipped files, which keeps their bytes unchanged.

    GeminiPromptBuilder (gemini.py) picks its answers in its own order, on purpose: the same seed must keep
    giving the prompts that were sent. So do not merge the two, even though they look alike.
    """

    QUARTER_TO_HOURS = tuple(hour for hour in HOURS if Phrasebook.quarter_to_is_clear(hour))  # all but 11
    # Parts for made-up place names (training only). The first words never appear in NEW_PLACES; the street words
    # do, as in real addresses, and made_up_place() never returns a name that is in NEW_PLACES or TRAIN_PLACES.
    NAME_WORDS = ("Copper", "Falcon", "Meadow", "Thistle", "Beacon", "Harvest", "Silver", "Hazel", "Sparrow",
                  "Bramble", "Clover", "Primrose", "Raven", "Saffron", "Tinker", "Walnut", "Amber", "Birch",
                  "Crystal", "Daisy", "Ember", "Frost", "Granite", "Juniper")
    NAME_STARTS = ("Tal", "Mir", "Quen", "Bram", "Cor", "Dun", "Fel", "Gar", "Hol", "Jen", "Kel", "Lor", "Pel",
                   "Ros", "Sal", "Tor", "Vel", "Wen", "Yar", "Zan", "Bel", "Cal", "Dor", "Fen")
    NAME_ENDS = ("ver", "by", "ton", "wick", "ford", "ley", "mere", "ham", "dale", "worth", "stead", "more", "field",
                 "brook", "bury", "well")
    STREET_WORDS = ("Road", "Lane", "Street", "Way", "Close", "Rise", "Wharf", "Court", "Avenue", "Square", "Park",
                    "Hill", "Gate", "Dock", "Yard", "Terrace", "Drive", "Grove", "Walk", "Point", "View", "Row",
                    "Place", "Crescent")

    def __init__(self, places, varied=0.0, quarter_to=0.0):
        self.places = places
        self.varied = varied
        self.quarter_to = quarter_to

    def sample(self, rng):
        """Returns the answer, and whether its time must be said as "quarter to ...". That choice is made here,
        in step 1, because a "quarter to" time must end in :45, so it decides the answer's time too."""
        action = rng.choice(ACTIONS)
        item = rng.choice(ITEMS)
        quantity = rng.choice(QUANTITIES)
        day = rng.choice(DAYS)
        quarter_to = bool(self.quarter_to) and rng.random() < self.quarter_to
        if quarter_to:  # "quarter to 5" is 16:45: one hour off was the first model's most common slip (lesson 8)
            hour, minute = rng.choice(self.QUARTER_TO_HOURS), 45
        else:
            hour, minute = rng.choice(HOURS), rng.choice(MINUTES)
        place = self.made_up_place(rng) if self.varied and rng.random() < self.varied else rng.choice(self.places)
        urgent = rng.random() < URGENT_SHARE
        return SampledAnswer(Answer(action, item, quantity, day, f"{hour:02d}:{minute:02d}", place, urgent), quarter_to)

    def made_up_place(self, rng):
        """A place name the model has never seen, so it must learn to copy names, not memorise them."""
        while True:
            first = (rng.choice(self.NAME_WORDS) if rng.random() < 0.5
                     else rng.choice(self.NAME_STARTS) + rng.choice(self.NAME_ENDS))
            name = f"{first} {rng.choice(self.STREET_WORDS)}"
            if name not in NEW_PLACES and name not in TRAIN_PLACES:
                return name


class MessageWriter:
    """Step 2: write one message that says exactly the given answer, in a random style."""

    GREETINGS = ("", "", "Hi! ", "Hello team. ", "Hey there. ", "Good morning. ")
    URGENT = (" It's urgent.", " ASAP please.", " Please do it as soon as possible.", " Right away please.",
              " This is urgent.")
    NOT_URGENT = ("", "", "", " No rush.")
    THANKS = ("", "", " Thanks!", " Thank you.", " Cheers.")

    def __init__(self, patterns):
        self.patterns = patterns

    def write(self, rng, answer, quarter_to=False):
        book = Phrasebook  # the class itself: its word lists and methods belong to the class
        times = book.time_phrases(answer.hour, answer.minute)
        if quarter_to and not any(t.startswith("quarter to") for t in times):
            raise ValueError(f"{answer.time} cannot be said as \"quarter to ...\"")
        words = {
            "act": rng.choice(book.verbs(answer.action)),
            "qty": rng.choice(book.quantity_phrases(answer.quantity)),
            "item": book.item_word(answer.item, answer.quantity),
            "place": f"{rng.choice(book.place_words(answer.action))} {answer.place}",
            "day": rng.choice(book.day_phrases(answer.day)),
            "time": "at " + (next(t for t in times if t.startswith("quarter to")) if quarter_to else rng.choice(times)),
        }
        words.update({self.capital(key): self.capital(value) for key, value in list(words.items())})
        body = rng.choice(self.patterns).format(**words)
        message = (rng.choice(self.GREETINGS) + body + rng.choice(self.URGENT if answer.urgent else self.NOT_URGENT)
                   + rng.choice(self.THANKS))
        if rng.random() < 0.15:
            message = message.lower()  # people often type in lower case
        elif rng.random() < 0.1:
            message = message.rstrip(".")
        return message

    @staticmethod
    def capital(text):
        return text[:1].upper() + text[1:]


class DatasetBuilder:
    """Repeats step 1 and step 2 until a file is full. No message appears twice in any file, not even in another
    letter case or without its end punctuation, so no test message can also be a training message."""

    def __init__(self, seed, avoid=()):
        self.rng = random.Random(seed)
        self.taken = {self.same_text(message) for message in avoid}

    @staticmethod
    def same_text(message):
        """The form used to decide whether two messages are the same: lower case, no end punctuation."""
        return message.lower().strip().rstrip(".!?")

    def build(self, count, sampler, writer):
        examples, tries = [], 0
        while len(examples) < count:
            tries += 1
            if tries > 100 * count + 1000:  # far more than needed: the sampler and writer cannot make enough new ones
                raise ValueError(f"could not make {count} different messages (made {len(examples)})")
            answer, quarter_to = sampler.sample(self.rng)
            message = writer.write(self.rng, answer, quarter_to)
            key = self.same_text(message)
            if key not in self.taken:
                self.taken.add(key)
                examples.append(Example(message, answer))
        return examples

    def make_files(self, train=3000, test=200, varied=0.0, quarter_to=0.0, train_only=False):
        """train: what the model learns from. test_same: new messages with the training patterns and places.
        test_new: patterns and places that never appear in training.

        All three files come from one stream of random numbers, in this order. So changing `train` (or `varied`,
        or `quarter_to`) also changes the test files. To try other training data against the same tests, use
        train_only=True and pass the test files' messages as `avoid`, as make_data.py --train-only does."""
        files = {"train": self.build(train, AnswerSampler(TRAIN_PLACES, varied, quarter_to),
                                     MessageWriter(TRAIN_PATTERNS))}
        if not train_only:
            files["test_same"] = self.build(test, AnswerSampler(TRAIN_PLACES), MessageWriter(TRAIN_PATTERNS))
            files["test_new"] = self.build(test, AnswerSampler(NEW_PLACES), MessageWriter(NEW_PATTERNS))
        return files


class JsonlFile:
    """A data file with one JSON object per line, such as {"message": "...", "answer": {...}}."""

    def __init__(self, path):
        self.path = Path(path)

    def rows(self):
        with open(self.path, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def examples(self):
        return [Example.from_dict(row) for row in self.rows()]

    def messages(self):
        return [row["message"] for row in self.rows()]

    def write_rows(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)

    def write(self, examples):
        self.write_rows(example.to_dict() for example in examples)
