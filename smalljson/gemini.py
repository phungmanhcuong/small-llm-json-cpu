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

from .data import NEW_PLACES, TRAIN_PLACES, DatasetBuilder, JsonlFile
from .phrasing import NUMBER_WORDS, PLURALS, Phrasebook
from .task import ACTIONS, DAYS, ITEMS, Answer, Example


class GeminiPromptBuilder:
    """Picks the answers first, then writes the prompts that ask Gemini for one message per answer.

    It draws its random numbers in its own order (the time first), not with AnswerSampler, because the published
    prompts and answers were made that way: the same seed must give the same files. The prompt keys ("JOB
    slj_r1_data1_u0") are the ones those prompts were sent with; "_u0" and "_u1" were two Gemini accounts."""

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
               "don't need the", "do not need the", "don't need them", "do not need them"),
    "return": ("return", "returned", "returning", "returns", "send back", "send them back", "send it back",
               "sent back", "take back", "bring back", "ship back"),
    "pickup": ("pick up", "picked up", "picking up", "pick-up", "pickup", "pick them up", "pick it up", "collect",
               "collected", "collecting", "collection", "come get", "come and get", "grab", "fetch"),
    "delivery": ("deliver", "delivered", "delivering", "delivery", "drop off", "dropped off", "drop-off", "bring",
                 "send over", "send", "sent", "ship", "shipped"),
}
_WORDS_BETWEEN = r"(?:\s+[^\s.,;:!?]+){1,8}?\s+"  # up to 8 words, in the same part of the sentence
SPLIT_VERBS = {  # a verb and its small word with words between: "send all 3 of these boxes back", "pick them up"
    "return": r"(?:send|sent|take|bring|ship)" + _WORDS_BETWEEN + "back",
    "pickup": r"(?:pick|picked)" + _WORDS_BETWEEN + "up",
    "delivery": r"(?:drop|dropped)" + _WORDS_BETWEEN + "off",
}
URGENT_WORDS = ("urgent", "urgently", "asap", "as soon as possible", "right away", "immediately", "a.s.a.p")
NEGATIONS = ("not", "no", "non", "never", "nothing", "isn't", "isnt", "aren't", "arent", "don't", "dont", "doesn't",
             "doesnt", "didn't", "didnt", "won't", "wont")  # "not urgent" does not say urgent
NOT_NEGATING_AFTER = ("delay", "delays", "later", "time", "waiting",  # "no delay", "no later" are not negations,
                      "forget", "worry", "hesitate", "wait",  # nor are "don't forget" and "don't wait",
                      "rush", "hurry")  # nor "no rush - deliver ...": "no" is about the rush
CLAUSE_END = r"[.,;:!?/\u2013\u2014]|\s-\s"  # a part of the sentence ends here (a spaced dash too)
TIME_WORDS = re.compile(r"(?<![\w:])\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)|(?<![\w:])\d{1,2}:\d{2}(?![\w:])"
                        r"|\bnoon\b|\bmidday\b|\bmidnight\b|\b(?:quarter|half) (?:past|to) \d{1,2}\b|\b\d{1,2} o'clock\b")


class MessageChecker:
    """Decides whether a message says exactly its answer: every fact present, nothing that contradicts it.

    When in doubt, it drops the message. A good message dropped by mistake costs one example; a wrong message
    kept by mistake teaches the model a wrong answer."""

    def __init__(self, phrasebook=None):
        self.book = phrasebook or Phrasebook()
        self.day_words = {day: self.words_for_day(day) for day in DAYS}

    def problems(self, message, answer):
        """The facts this message gets wrong or leaves out (an empty list means it says its answer)."""
        text = message.lower()
        checks = {"place": lambda: self.says_place(text, answer), "quantity": lambda: self.says_quantity(text, answer),
                  "time": lambda: self.says_time(text, answer), "day": lambda: self.says_day(message, answer),
                  "action": lambda: self.says_action(text, answer), "urgent": lambda: self.says_urgency(text, answer)}
        return [fact for fact, says in checks.items() if not says()]

    @staticmethod
    def has(text, phrase):
        """True if the phrase appears as whole words ("grab" is in "grab 3", not in "grabbed")."""
        return re.search(r"(?<![\w])" + re.escape(phrase.lower()) + r"(?![\w])", text) is not None

    @staticmethod
    def said_plainly(text, pattern, window):
        """True if the pattern (a regular expression) appears with no negation ("not", "don't", ...) among the
        `window` words before it, in the same part of the sentence, and is not answered "no" right after it
        ("Urgent? No."). "No" before "delay" and "don't" before "forget" are not negations."""
        for match in re.finditer(r"(?<![\w])" + pattern + r"(?![\w])", text):
            words = re.findall(r"[\w']+", re.split(CLAUSE_END, text[:match.start()])[-1])[-window:]
            following = [*words[1:], match.group(0).split()[0]]
            negated = any(word in NEGATIONS and after not in NOT_NEGATING_AFTER for word, after in zip(words, following))
            if not negated and not re.match(r"\s*\?\s*(?:no|not)\b", text[match.end():]):
                return True
        return False

    def says_place(self, text, answer):
        """The place appears as whole words ("Pine Road" is not in "Alpine Road"), and no other known place does."""
        others = [place for place in (*TRAIN_PLACES, *NEW_PLACES) if place != answer.place]
        return self.has(text, answer.place) and not any(self.has(text, place) for place in others)

    def says_quantity(self, text, answer):
        """The number comes right before the item word, so this check covers the item too. At most two other
        words may stand between ("7 big heavy boxes"), and they may not be numbers, times or the end of a phrase:
        "at 10 grab 4 boxes" and "at 5 pm, box pickup" do not say 10 or 5 boxes. For one item, "an" counts too
        ("an envelope"), and the item must be singular: "a dozen boxes" is not one box."""
        nouns = [answer.item, self.book.plural(answer.item)]
        others = [word for item, plural in PLURALS.items() if item != answer.item for word in (item, plural)]
        if any(self.has(text, word) for word in others):  # "2 pallets or boxes": another item, so unclear
            return False
        numbers = self.book.quantity_phrases(answer.quantity)
        if answer.quantity == 1:
            numbers, nouns = [*numbers, "an"], [answer.item]
        not_a_gap_word = r"(?!\d|(?:" + "|".join((*NUMBER_WORDS, "dozen", "am", "pm", r"a\.m", r"p\.m", "o'clock")) + \
            r")(?![\w]))"
        gap = r"(?:\s+" + not_a_gap_word + r"[^\s.,;:!?]+){0,2}?"
        return any(re.search(r"(?<![\w])" + re.escape(n.lower()) + gap + r"\s+" + noun + r"(?![\w])", text)
                   for n in numbers for noun in nouns)

    def says_time(self, text, answer):
        """One of the time's forms appears, and no other time does ("at 2 pm or 4 pm" is unclear). A form with
        its half of the day ("9 am", "half past 9 in the morning") is enough. A bare clock time up to 12:59
        ("9:00") could mean either half, so it counts only if the message never names the other half: "9:00 pm"
        and "this evening at 9:00" do not say 09:00, and "12:00 tonight" is not noon."""
        forms = self.time_forms(answer.hour, answer.minute)
        spans = [m.span() for form in forms for m in re.finditer(r"(?<![\w])" + re.escape(form) + r"(?![\w])", text)]
        if not spans or any(not any(a <= m.start() and m.end() <= b for a, b in spans) for m in TIME_WORDS.finditer(text)):
            return False
        found = [form for form in forms if self.has(text, form)]
        if any(re.search(r"[a-z]", form) for form in found) or answer.hour > 12:  # 13:00 and later: one reading
            return True
        other_half = ("pm", "p.m.", "afternoon", "evening", "tonight", "night") if answer.hour < 12 else \
            ("am", "a.m.", "morning", "midnight", "tonight", "night", "evening")
        return not any(self.has(text, word) for word in other_half)

    def says_day(self, message, answer):
        """Exactly one day is mentioned, and it is the right one."""
        return self.days_said(message) == {answer.day}

    def days_said(self, message):
        """The days a message mentions. "sat" and "sun" are also ordinary words ("the boxes sat there"), so they
        count only as "Sat" and "Sun", or after a word such as "on" or "this"."""
        text, said = message.lower(), set()
        for day, words in self.day_words.items():
            for word in words:
                if word in ("sat", "sun"):
                    found = re.search(r"(?<![\w])" + word.capitalize() + r"(?![\w])", message) or \
                        re.search(r"(?<![\w])(?:on|this|next|by|until|till|every|from)\s+" + word + r"(?![\w])", text)
                else:
                    found = self.has(text, word)
                if found:
                    said.add(day)
                    break
        return said

    def says_action(self, text, answer):
        """The first action whose words appear plainly decides ("send back" is a return, so returns are checked
        before deliveries; "do not cancel" is not a cancellation). Split verbs count: "send 3 boxes back"."""
        for action, words in ACTION_WORDS.items():
            patterns = [re.escape(word) for word in words] + ([SPLIT_VERBS[action]] if action in SPLIT_VERBS else [])
            if any(self.said_plainly(text, pattern, 2) for pattern in patterns):
                return action == answer.action
        return False

    def says_urgency(self, text, answer):
        """An urgency word counts unless it is negated, up to 6 words before it ("not urgent", "not at all
        urgent", "we do not need this delivered right away")."""
        urgent = any(self.said_plainly(text, re.escape(word), 6) for word in URGENT_WORDS)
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
        if (hour, minute) == (11, 45):  # "quarter to 12" alone is unclear; these are not
            forms |= {"quarter to noon", "quarter to midday", "quarter to 12 in the morning"}
        return {form.lower() for form in forms}

    @staticmethod
    def words_for_day(day):
        if day == "today":
            return ["today"]
        if day == "tomorrow":
            return ["tomorrow", "tmrw", "tmr"]
        longer = {"Tuesday": ["tues"], "Wednesday": ["weds"], "Thursday": ["thur", "thurs"]}.get(day, [])
        return [day.lower(), day[:3].lower(), *longer]


class GeminiReplies:
    """Reads Gemini's reply files and keeps only the messages that say their answer."""

    LINE = re.compile(r"^\s*(g\d+_\d{3,})\s*\t\s*(.+?)\s*$")  # an id, a TAB, the message

    def __init__(self, answers_path, checker=None, avoid=()):
        self.answers = {row["id"]: row for row in JsonlFile(answers_path).rows()}
        self.checker = checker or MessageChecker()
        self.avoid = {DatasetBuilder.same_text(message) for message in avoid}  # e.g. the code-written messages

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
        """Returns the kept examples ({"train": [...], "test": [...]}) and a report: how many messages were
        dropped, and how often each check failed. A message that repeats a kept one (or one in `avoid`), ignoring
        capitals and end punctuation, is dropped too, so the same message can never be in two files."""
        kept = {"train": [], "test": []}
        report = {"replies": len(reply_paths), "lines": 0, "kept": 0, "dropped": 0, "missing": 0, "failed_checks": {}}
        seen = set(self.avoid)
        for ident, message in self.lines(reply_paths):
            report["lines"] += 1
            row = self.answers[ident]
            answer = Answer.from_dict(row["answer"])
            wrong = self.checker.problems(message, answer)
            if DatasetBuilder.same_text(message) in seen:
                wrong.append("repeated")
            for fact in wrong:
                report["failed_checks"][fact] = report["failed_checks"].get(fact, 0) + 1
            if wrong:
                report["dropped"] += 1
                continue
            seen.add(DatasetBuilder.same_text(message))
            split = "train" if row["send"] <= train_sends else "test"
            kept[split].append(Example(message, answer, ident))
        report["kept"] = sum(len(examples) for examples in kept.values())
        report["missing"] = len(self.answers) - report["lines"]
        return kept, report
