"""Messages written by Gemini, with answers picked and checked by code.

Gemini only writes the wording. Code picks each answer before Gemini sees it, and keeps a message only if it can
find every fact of the answer in the text.

    GeminiPromptBuilder  picks the answers and writes one prompt file per send
    MessageChecker       decides whether one message says exactly its answer
    GeminiReplies        reads Gemini's replies, keeps the messages that pass, splits them into train and test
"""
import json
import random
import re
from pathlib import Path

from .data import TRAIN_PLACES, DatasetBuilder, JsonlFile
from .phrasing import Phrasebook
from .task import ACTIONS, DAYS, ITEMS, Answer, Example


class GeminiPromptBuilder:
    """Picks the answers first, then writes the prompts that ask Gemini for one message per answer."""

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

    def __init__(self, seed=1206, per_send=100):
        self.rng = random.Random(seed)
        self.per_send = per_send

    def pick_answer(self):
        rng = self.rng
        hour, minute = rng.randint(8, 19), rng.choice([0, 15, 30, 45])
        action, item = rng.choice(ACTIONS), rng.choice(ITEMS)
        quantity, day, place = rng.randint(1, 20), rng.choice(DAYS), rng.choice(TRAIN_PLACES)
        return Answer(action, item, quantity, day, f"{hour:02d}:{minute:02d}", place, rng.random() < 0.3)

    def write(self, out, sends=6):
        """Writes prompts/<key>.md for each send, and answers.jsonl with every answer and its id."""
        out = Path(out)
        (out / "prompts").mkdir(parents=True, exist_ok=True)
        answers = []
        for send in range(1, sends + 1):
            account = (send - 1) % 2  # the sends alternate between two Gemini accounts
            key = f"slj_r1_data{send}_u{account}"
            lines = []
            for number in range(1, self.per_send + 1):
                ident, answer = f"g{send}_{number:03d}", self.pick_answer()
                answers.append({"id": ident, "send": send, "answer": answer.to_dict()})
                lines.append(f"{ident}\t{json.dumps(answer.to_dict())}")
            (out / "prompts" / f"{key}.md").write_text(self.HEAD.format(key=key) + "\n".join(lines) + "\n")
            print(f"{account}:prompts/{key}.md")
        JsonlFile(out / "answers.jsonl").write_rows(answers)


ACTION_WORDS = {  # the first action whose words appear decides; "return" is checked before "delivery" ("send back")
    "cancel": ("cancel", "cancelled", "canceled", "cancelling", "canceling", "call off", "scrap", "no longer need",
               "don't need the", "do not need the", "don't need them", "do not need them", "don't need it",
               "do not need it"),
    "return": ("return", "returned", "returning", "returns", "send back", "send them back", "send it back",
               "sent back", "take back", "bring back", "ship back"),
    "pickup": ("pick up", "picked up", "picking up", "pick-up", "pickup", "pick them up", "pick it up", "collect",
               "collected", "collecting", "collection", "come get", "come and get", "grab", "fetch"),
    "delivery": ("deliver", "delivered", "delivering", "delivery", "drop off", "dropped off", "drop-off", "bring",
                 "send over", "send", "sent", "ship", "shipped"),
}
URGENT_WORDS = ("urgent", "urgently", "asap", "as soon as possible", "right away", "immediately", "a.s.a.p")
NEGATIONS = ("not", "no", "non", "isn't", "isnt", "never", "nothing")  # "not urgent" does not say urgent


class MessageChecker:
    """Decides whether a message says exactly its answer: every fact present, nothing that contradicts it."""

    def __init__(self, phrasebook=None):
        self.book = phrasebook or Phrasebook()
        self.day_words = {day: self.words_for_day(day) for day in DAYS}

    def problems(self, message, answer):
        """The facts this message gets wrong or leaves out (an empty list means it says its answer)."""
        text = message.lower()
        checks = {"place": self.says_place, "quantity": self.says_quantity, "time": self.says_time,
                  "day": self.says_day, "action": self.says_action, "urgent": self.says_urgency}
        return [fact for fact, says in checks.items() if not says(text, answer)]

    @staticmethod
    def has(text, phrase):
        """True if the phrase appears as whole words ("grab" is in "grab 3", not in "grabbed")."""
        return re.search(r"(?<![\w])" + re.escape(phrase.lower()) + r"(?![\w])", text) is not None

    def says_place(self, text, answer):
        return answer.place.lower() in text

    def says_quantity(self, text, answer):
        """The number comes before the item, with at most two words between ("7 big heavy boxes"). For one item,
        "an" counts too ("an envelope"), and the item must be singular: "a dozen boxes" is not one box."""
        nouns = [answer.item, self.book.plural(answer.item)]
        numbers = self.book.quantity_phrases(answer.quantity)
        if answer.quantity == 1:
            numbers, nouns = [*numbers, "an"], [answer.item]
        return any(re.search(r"(?<![\w])" + re.escape(n.lower()) + r"(?:\s+\S+){0,2}?\s+" + noun + r"(?![\w])", text)
                   for n in numbers for noun in nouns)

    def says_time(self, text, answer):
        """One of the time's forms appears. A bare clock time such as "9:00" must not be followed by the other half
        of the day: "9:00 pm" does not say 09:00."""
        other_half = ("pm", "p.m.", "in the afternoon", "in the evening", "at night") if answer.hour < 12 else \
            ("am", "a.m.", "in the morning")
        wrong_after = r"(?!\s*(?:" + "|".join(map(re.escape, other_half)) + r"))"
        for form in self.time_forms(answer.hour, answer.minute):
            pattern = r"(?<![\w])" + re.escape(form) + r"(?![\w])"
            if not re.search(r"[a-z]", form):  # a bare clock time, with no "am", "pm" or day part of its own
                pattern += wrong_after
            if re.search(pattern, text):
                return True
        return False

    def says_day(self, text, answer):
        """Exactly one day is mentioned, and it is the right one."""
        said = {day for day, words in self.day_words.items() if any(self.has(text, w) for w in words)}
        return said == {answer.day}

    def says_action(self, text, answer):
        for action, words in ACTION_WORDS.items():
            if any(self.has(text, w) for w in words):
                return action == answer.action
        return False

    def says_urgency(self, text, answer):
        """An urgency word counts unless "not", "no" or a similar word comes up to two words before it, in the
        same part of the sentence ("not urgent", "not very urgent"; but "No, it's urgent" is urgent)."""
        urgent = False
        for word in URGENT_WORDS:
            for match in re.finditer(r"(?<![\w])" + re.escape(word) + r"(?![\w])", text):
                clause = re.split(r"[.,;:!?]", text[:match.start()])[-1]
                if not set(re.findall(r"[\w']+", clause)[-2:]) & set(NEGATIONS):
                    urgent = True
        return urgent == answer.urgent

    def time_forms(self, hour, minute):
        """All the ways a person may write this time, in lower case. Wider than the data maker's own list."""
        book = self.book
        forms = set(book.time_phrases(hour, minute))
        h12, ampm = hour % 12 or 12, ("am" if hour < 12 else "pm")
        dotted = "a.m." if hour < 12 else "p.m."
        clocks = [f"{h12}:{minute:02d}"] + ([f"{h12}"] if minute == 0 else [])  # "4:00 pm" and "4 pm"
        for clock in clocks:
            forms |= {f"{clock} {ampm}", f"{clock}{ampm}", f"{clock} {dotted}", f"{clock}{dotted}",
                      f"{clock} {book.period(hour)}"}
        forms.add(f"{hour}:{minute:02d}")
        if minute == 45 and hour + 1 != 12:  # 16:45 is "quarter to 5" in the afternoon or in the evening
            forms.add(f"quarter to {(hour + 1) % 12 or 12} {book.period(hour)}")
        return {form.lower() for form in forms}

    @staticmethod
    def words_for_day(day):
        if day == "today":
            return ["today"]
        if day == "tomorrow":
            return ["tomorrow", "tmrw", "tmr"]
        return [day.lower(), day[:3].lower()]


class GeminiReplies:
    """Reads Gemini's reply files and keeps only the messages that say their answer."""

    LINE = re.compile(r"^\s*(g\d+_\d{3})\s*\t\s*(.+?)\s*$")  # an id, a TAB, the message

    def __init__(self, answers_path, checker=None):
        self.answers = {row["id"]: row for row in JsonlFile(answers_path).rows()}
        self.checker = checker or MessageChecker()

    def lines(self, reply_paths):
        """(id, message) for every answer line in the replies. If an id appears twice, the first copy counts."""
        seen = set()
        for path in reply_paths:
            for line in Path(path).read_text().splitlines():
                match = self.LINE.match(line)
                if match and match.group(1) in self.answers and match.group(1) not in seen:
                    seen.add(match.group(1))
                    yield match.group(1), match.group(2)

    def check(self, reply_paths, train_sends=4):
        """Returns the kept examples ({"train": [...], "test": [...]}) and a report of what was dropped and why.
        A message that repeats an earlier one (ignoring capitals and end punctuation) is dropped, so the same
        message can never be in both the training and the test file."""
        kept = {"train": [], "test": []}
        report = {"replies": len(reply_paths), "lines": 0, "kept": 0, "missing": 0, "dropped": {}}
        seen = set()
        for ident, message in self.lines(reply_paths):
            report["lines"] += 1
            if DatasetBuilder.same_text(message) in seen:
                report["dropped"]["repeated"] = report["dropped"].get("repeated", 0) + 1
                continue
            seen.add(DatasetBuilder.same_text(message))
            row = self.answers[ident]
            answer = Answer.from_dict(row["answer"])
            wrong = self.checker.problems(message, answer)
            for fact in wrong:
                report["dropped"][fact] = report["dropped"].get(fact, 0) + 1
            if not wrong:
                split = "train" if row["send"] <= train_sends else "test"
                kept[split].append(Example(message, answer, ident))
        report["kept"] = sum(len(examples) for examples in kept.values())
        report["missing"] = len(self.answers) - report["lines"]
        return kept, report
