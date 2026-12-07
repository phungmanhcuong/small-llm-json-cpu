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

from smalljson.parts.data.task import ACTIONS, DAYS, HOURS, ITEMS, MINUTES, QUANTITIES, URGENT_SHARE, Answer, Example
from smalljson.support.data import NEW_PLACES, TRAIN_PLACES, DatasetBuilder, JsonlFile
from smalljson.support.phrasing import Phrasebook


class GeminiPromptBuilder:
    """Picks the answers first, then writes the prompts that ask Gemini for one message per answer.

    It draws its random numbers in its own order (the time first), not with AnswerSampler, because the published
    prompts and answers were made that way: the same seed must give the same files. The prompt keys ("JOB
    slj_r1_data1_u0") are the ones those prompts were sent with; "_u0" and "_u1" were two Gemini accounts.

    Every answer uses a training place, also in the sends that become the Gemini test file: that file tests new
    wording, not new places (test_new.jsonl tests those)."""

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
        hour, minute = rng.choice(HOURS), rng.choice(MINUTES)
        action, item = rng.choice(ACTIONS), rng.choice(ITEMS)
        quantity, day, place = rng.choice(QUANTITIES), rng.choice(DAYS), rng.choice(TRAIN_PLACES)
        return Answer(action, item, quantity, day, f"{hour:02d}:{minute:02d}", place, rng.random() < URGENT_SHARE)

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
            (out / "prompts" / f"{key}.md").write_text(self.HEAD.format(key=key) + "\n".join(lines) + "\n",
                                                       encoding="utf-8")
            print(f"{account}:prompts/{key}.md")
        JsonlFile(out / "answers.jsonl").write_rows(answers)


ACTION_WORDS = {  # words that show each action
    "cancel": ("cancel", "cancelled", "canceled", "cancelling", "canceling", "call off", "scrap", "no longer need"),
    "return": ("return", "returned", "returning", "returns", "send back", "send them back", "send it back",
               "sent back", "sending back", "take back", "taking back", "bring back", "bringing back", "ship back",
               "shipped back", "shipping back"),
    "pickup": ("pick up", "picked up", "picking up", "pick-up", "pickup", "pick them up", "pick it up", "collect",
               "collected", "collecting", "collection", "come get", "come and get", "grab", "fetch"),
    "delivery": ("deliver", "delivered", "delivering", "delivery", "drop off", "dropped off", "dropping off",
                 "drop-off", "bring", "send over", "ship", "shipped"),  # not a bare "send" ("send a driver to collect")
}
_WORDS_BETWEEN = r"(?:\s+(?!(?:and|then|or|but)(?![\w]))[^\s.,;:!?]+){1,8}?\s+"  # up to 8 words, in the same part
# of the sentence: not across "and" or "then" ("bring 3 boxes to Pine Road and call me back" is no return)
_NOT_A_PLACE = r"(?<!\bthe )(?<!\ba )(?<!\ban )(?<!\bour )(?<!\byour )(?<!\btheir )"  # "the back door" is a place
SPLIT_VERBS = {  # a verb and its small word with words between: "send all 3 of these boxes back", "pick them up"
    "return": r"(?:send|sending|sent|take|taking|bring|bringing|ship|shipping|shipped)" + _WORDS_BETWEEN +
              _NOT_A_PLACE + "back",
    "pickup": r"(?:pick|picking|picked)" + _WORDS_BETWEEN + "up",
    "delivery": r"(?:drop|dropping|dropped)" + _WORDS_BETWEEN + "off",
}
URGENT_WORDS = ("urgent", "urgently", "asap", "as soon as possible", "right away", "immediately", "a.s.a.p")
NEGATIONS = ("not", "no", "non", "never", "nothing", "isn't", "isnt", "aren't", "arent", "don't", "dont", "doesn't",
             "doesnt", "didn't", "didnt", "won't", "wont", "cannot", "can't", "cant", "couldn't", "couldnt",
             "wouldn't", "wouldnt", "shouldn't", "shouldnt")  # "not urgent" does not say urgent
NOT_NEGATING_AFTER = ("delay", "delays", "later", "time", "waiting",  # "no delay", "no later" are not negations,
                      "forget", "worry", "hesitate", "wait",  # nor are "don't forget" and "don't wait",
                      "rush", "hurry")  # nor "no rush - deliver ...": "no" is about the rush
CLAUSE_END = r"(?<!\d)[.:]|[.:](?!\d)|[,;!?/\u2013\u2014]|\s-\s"  # a part of the sentence ends here (a spaced
# dash too); a ":" or "." with a digit on both sides does not end one ("9:30", "1.5")
ANSWERED_NO = re.compile(r"""
      \s* \? \s* (?: no | not )\b                                        # "Pickup? No.", "Urgent? Not really."
    | \s* [:\-\u2013\u2014] \s* (?: no | not | none | false ) \s* (?: [.,;!?] | $ )  # "Urgent: no." (nothing more)
""", re.VERBOSE)
URGENCY_ANSWERED_NO = re.compile(r"""
      \s* \? \s* (?: no | not )\b                                        # "Urgent? No."
    | \s* [:\-\u2013\u2014] \s* (?: no | not | none | false )\b          # "Urgent: no rush.", "urgent - not really"
      (?! \s+ (?: later | delay | delays | time | waiting )\b )         # but "ASAP - no later than 5" is urgent
""", re.VERBOSE)  # wider than ANSWERED_NO, which must leave "Delivery - not urgent" a delivery
GREETING = re.compile(r"\bgood morning\b")  # a greeting, not the time of the delivery
HOUR_WORDS = "|".join(Phrasebook.NUMBER_WORDS[1:13])  # "one" to "twelve": "half past three" is a time too
TIME_WORDS = re.compile(r"""
      (?<![\w:]) \d{1,2} (?: :\d{2} )? \s* (?: (?:am|pm)(?![\w]) | a\.m\. | p\.m\. )   # 5 pm, 5:30am, 5 p.m.
    | (?<![\w:]) \d{1,2} (?: :\d{2} )? \s in \s the \s (?: morning | afternoon | evening )\b  # 9:00 in the evening
    | (?<![\w:]) \d{1,2}:\d{2} (?![\w:])                                               # 17:30, 9:15
    | \b(?: quarter | half ) \s (?: past | to ) \s (?: \d{1,2} | HOURS | noon | midday | midnight )\b  # half past 3
    | \b(?: noon | midday | midnight )\b
    | \b(?: \d{1,2} | HOURS ) \s o'clock\b                                             # 5 o'clock, five o'clock
""".replace("HOURS", HOUR_WORDS), re.VERBOSE)  # the order matters: at each place the first rule that fits wins, so
# "9:00 in the evening" is one time
NUMBER_START = r"(?<![\w:.\-])(?<!half )"  # a number stands alone: the 15 of "09:15", the 5 of "1.5" and the
# "a dozen" of "half a dozen" are not quantities
NUMBER_WORDS = Phrasebook.NUMBER_WORDS
BIG_NUMBERS = {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
               "hundred": 100}  # number words above twenty, which no answer has
ANY_NUMBER = r"(\d+|" + "|".join((*NUMBER_WORDS, *BIG_NUMBERS)) + r")"
GAP = r"(?:\s+(?!\d|(?:" + "|".join((*NUMBER_WORDS, *BIG_NUMBERS, "dozen", "am", "pm", r"a\.m", r"p\.m", "o'clock")) + \
    r")(?![\w]))[^\s.,;:!?]+){0,2}?"  # at most two words, which are not numbers, times or the end of a phrase
NUMBER_BEFORE = re.compile(  # a number just before another one: "2 or 3 boxes", "2 to 3", "thirty five"
    NUMBER_START + ANY_NUMBER + r"(?:\s+(?:or|to|and)\s+|\s*[-\u2013]\s*|\s+)$")
MORE_QUANTITY_PHRASES = {1: ["an"], 6: ["half a dozen"]}  # ways people write a number that the data maker does not


def as_whole_words(pattern):
    """A regular expression that finds the pattern only as whole words: "grab" in "grab 3", not in "grabbed"."""
    return r"(?<![\w])" + pattern + r"(?![\w])"


class MessageChecker:
    """Decides whether a message says exactly its answer: every fact present, nothing that contradicts it.

    When in doubt, it drops the message. A good message dropped by mistake costs one example; a wrong message
    kept by mistake teaches the model a wrong answer."""

    def __init__(self):
        self.day_words = {day: self.words_for_day(day) for day in DAYS}

    def problems(self, message, answer):
        """The facts this message gets wrong or leaves out (an empty list means it says its answer)."""
        checks = {"place": self.says_place, "quantity": self.says_quantity, "time": self.says_time,
                  "day": self.says_day, "action": self.says_action, "urgent": self.says_urgency}
        return [fact for fact, says in checks.items() if not says(message, answer)]

    @staticmethod
    def has(text, phrase):
        """True if the phrase appears as whole words ("grab" is in "grab 3", not in "grabbed")."""
        return re.search(as_whole_words(re.escape(phrase.lower())), text) is not None

    @staticmethod
    def plain_matches(text, pattern, window, answered_no=ANSWERED_NO):
        """Where the pattern (a regular expression) appears with no negation ("not", "don't", ...) among the
        `window` words before it, in the same part of the sentence, and is not answered "no" right after it
        ("Urgent? No.", "Urgent: no."). "No" before "delay" and "don't" before "forget" are not negations."""
        spans = []
        for match in re.finditer(as_whole_words(pattern), text):
            before = re.sub(r"\b([ap])\.m\.", r"\1m", text[:match.start()])  # the dots of "9 a.m." end no sentence
            words = re.findall(r"[\w']+", re.split(CLAUSE_END, before)[-1])[-window:]
            following = [*words[1:], match.group(0).split()[0]]
            negated = any(word in NEGATIONS and after not in NOT_NEGATING_AFTER for word, after in zip(words, following))
            if not negated and not answered_no.match(text, match.end()):
                spans.append(match.span())
        return spans

    def says_place(self, message, answer):
        """The place appears as whole words ("Pine Road" is not in "Alpine Road"), and no other known place does."""
        text = message.lower()
        others = [place for place in (*TRAIN_PLACES, *NEW_PLACES) if place != answer.place]
        return self.has(text, answer.place) and not any(self.has(text, place) for place in others)

    def says_quantity(self, message, answer):
        """The answer's number, and no other number, stands right before the item word ("7 big heavy boxes": at
        most two words between, and they are not numbers or times). This check covers the item too: another
        item word makes the message unclear ("2 pallets or boxes"). For one item, "an" counts ("an envelope"),
        and the plural must not appear: "a parcel pickup for 5 parcels" is not one parcel."""
        text = message.lower()
        plurals = Phrasebook.PLURALS
        others = [word for item, plural in plurals.items() if item != answer.item for word in (item, plural)]
        if any(self.has(text, word) for word in others):
            return False
        if answer.quantity == 1 and self.has(text, plurals[answer.item]):
            return False
        return self.quantities_said(text, answer.item) == {answer.quantity}

    def quantities_said(self, text, item):
        """Every number that stands right before the item word, and any number just before that one: "2 or 3
        boxes" and "twenty two boxes" each say two numbers, so the count is unclear. The numbers 1 to 20 count in
        every form of the phrasebook; bigger ones count too ("25 boxes", "thirty boxes"), so they are not missed."""
        text = re.sub(r"(?<=\w)[-–](?=\w)", " - ", text)  # "2-3 boxes", "twenty-five boxes": two numbers
        said = set()
        for number in QUANTITIES:
            nouns = [item] if number == 1 else [item, Phrasebook.PLURALS[item]]
            phrases = Phrasebook.quantity_phrases(number) + MORE_QUANTITY_PHRASES.get(number, [])
            for phrase in phrases:
                for noun in nouns:
                    pattern = NUMBER_START + re.escape(phrase) + GAP + r"\s+" + noun + r"(?![\w])"
                    for match in re.finditer(pattern, text):
                        said |= {number, *self.number_before(text, match.start())}
        for noun in (item, Phrasebook.PLURALS[item]):  # numbers the loop above does not see
            for match in re.finditer(NUMBER_START + ANY_NUMBER + GAP + r"\s+" + noun + r"(?![\w])", text):
                value = self.number_value(match.group(1))
                if value not in QUANTITIES or (value == 1 and noun != item):  # "25 boxes"; the "one" of "twenty-one boxes"
                    said |= {value, *self.number_before(text, match.start())}
            for match in re.finditer(NUMBER_START + ANY_NUMBER + r"\s+dozen" + GAP + r"\s+" + noun + r"(?![\w])", text):
                said.add(12 * self.number_value(match.group(1)))  # "2 dozen boxes" is 24
        return said

    @classmethod
    def number_before(cls, text, start):
        """The number just before position `start`, if there is one: in "2 or 3 boxes", the 2 before the 3."""
        found = NUMBER_BEFORE.search(text[:start])
        return {cls.number_value(found.group(1))} if found else set()

    @staticmethod
    def number_value(word):
        """A number written in digits or as a word: "25" -> 25, "five" -> 5, "thirty" -> 30."""
        if word.isdigit():
            return int(word)
        return NUMBER_WORDS.index(word) if word in NUMBER_WORDS else BIG_NUMBERS[word]

    def says_time(self, message, answer):
        """One of the time's forms appears, and no other time does ("at 2 pm or 4 pm" is unclear). A form with
        its half of the day ("9 am", "half past 9 in the morning") is enough. A bare clock time up to 12:59
        ("9:00") could mean either half, so it counts only if the message never names the other half: "9:00 pm"
        and "this evening at 9:00" do not say 09:00, and "12:00 tonight" is not noon. The greeting "Good morning"
        is not about the time ("Good morning, at 12:00" is noon), but "Good evening, at 9:00" stays unclear."""
        text = GREETING.sub(" ", message.lower())
        forms = self.time_forms(answer.hour, answer.minute)
        # A form counts as whole words, and not as part of a longer clock time: "09:15" is not in "14:09:15".
        spans = [m.span() for form in forms
                 for m in re.finditer(r"(?<!\d:)" + as_whole_words(re.escape(form)) + r"(?!:\d)", text)]
        if not spans or any(not any(a <= m.start() and m.end() <= b for a, b in spans) for m in TIME_WORDS.finditer(text)):
            return False
        found = [form for form in forms if self.has(text, form)]
        if any(re.search(r"[a-z]", form) for form in found) or answer.hour > 12:  # 13:00 and later: one reading
            return True
        # Not "am" on its own: "I am" is common, and "12:30 am" is already caught above as a second time.
        other_half = ("pm", "p.m.", "afternoon", "evening", "tonight", "night") if answer.hour < 12 else \
            ("a.m.", "morning", "midnight", "tonight", "night", "evening")
        return not any(self.has(text, word) for word in other_half)

    def says_day(self, message, answer):
        """Exactly one day is mentioned, and it is the right one."""
        return self.days_said(message) == {answer.day}

    def days_said(self, message):
        """The days a message mentions. "sat" and "sun" are also ordinary words ("the boxes sat there"), so they
        count only as "Sat", "SAT", "Sun" and "SUN", after a word such as "on", "this" or "or", or in a list of
        days ("mon/sat", "fri, sat")."""
        text, said = message.lower(), set()
        for day, words in self.day_words.items():
            for word in words:
                if word in ("sat", "sun"):
                    found = re.search(as_whole_words(word.capitalize()), message) or \
                        re.search(as_whole_words(word.upper()), message) or \
                        re.search(as_whole_words(r"(?:on|this|next|by|until|till|every|from|for|or)\s+" + word), text) or \
                        re.search(r"[/,&]\s*" + word + r"(?![\w])", text)
                else:
                    found = self.has(text, word)
                if found:
                    said.add(day)
                    break
        return said

    def says_action(self, message, answer):
        """Exactly one action is plainly named. A cancellation may name what it cancels, right after the cancel
        word ("cancel the pickup of"), and a return may contain a delivery word ("send them back"); any other mix
        is unclear ("pick up and deliver", "cancel the pickup and deliver 2 boxes"). Negated words do not count,
        up to 4 words back ("do not cancel", "we don't need a pickup")."""
        text = message.lower()
        found = {action: [span for pattern in self.action_patterns(action) for span in self.plain_matches(text, pattern, 4)]
                 for action in ACTION_WORDS}
        if found["cancel"]:
            others = [span for action, spans in found.items() if action != "cancel" for span in spans]
            return answer.action == "cancel" and all(self.named_by_cancel(text, span, found["cancel"])
                                                     for span in others)
        found["delivery"] = [(a, b) for a, b in found["delivery"]
                             if not any(start <= a and b <= stop for start, stop in found["return"])]
        return [action for action, spans in found.items() if spans] == [answer.action]

    @staticmethod
    def named_by_cancel(text, span, cancels):
        """Whether the action word at `span` is what a cancel word cancels: right after the cancel word, with at
        most 3 words between ("cancel the pickup of", "cancel the 9:30 delivery"), or before a "cancelled", with
        at most 12 words between ("the delivery of 3 boxes is cancelled"). Always in the same part of the
        sentence, with no "and" or "then" between. A clock time or "a.m." counts as one word."""
        word = r"(?:\d{1,2}[:.]\d{2}|[ap]\.m\.|[^\s.,;:!?]+)"

        def close(gap, most):
            return re.fullmatch(r"(?:\s+(?!(?:and|then|or|but)(?![\w]))" + word + r"){0," + str(most) + r"}\s+", gap)
        start, end = span
        return any(close(text[cancel_end:start], 3) or
                   (text[cancel_start:cancel_end] in ("cancelled", "canceled") and close(text[end:cancel_start], 12))
                   for cancel_start, cancel_end in cancels)

    @staticmethod
    def action_patterns(action):
        words = [re.escape(word) for word in ACTION_WORDS[action]]
        return words + ([SPLIT_VERBS[action]] if action in SPLIT_VERBS else [])

    def says_urgency(self, message, answer):
        """An urgency word counts unless it is negated, up to 6 words before it ("not urgent", "not at all
        urgent", "we do not need this delivered right away"), or answered "no" after it ("Urgent: no rush")."""
        text = message.lower()
        urgent = any(self.plain_matches(text, re.escape(word), 6, URGENCY_ANSWERED_NO) for word in URGENT_WORDS)
        return urgent == answer.urgent

    def time_forms(self, hour, minute):
        """All the ways a person may write this time, in lower case. Wider than the data maker's own list."""
        book = Phrasebook
        forms = set(book.time_phrases(hour, minute))
        h12, ampm = hour % 12 or 12, ("am" if hour < 12 else "pm")
        dotted = "a.m." if hour < 12 else "p.m."
        clocks = [f"{h12}:{minute:02d}", f"{h12:02d}:{minute:02d}"] + ([f"{h12}"] if minute == 0 else [])
        for clock in clocks:  # "4:00 pm", "04:00 pm" and "4 pm"
            forms |= {f"{clock} {ampm}", f"{clock}{ampm}", f"{clock} {dotted}", f"{clock}{dotted}",
                      f"{clock} {book.period(hour)}"}
        forms.add(f"{hour}:{minute:02d}")
        for clock in (f"{hour}:{minute:02d}", f"{hour:02d}:{minute:02d}"):  # 24-hour time with its part of the day
            forms.add(f"{clock} {book.period(hour)}")  # "17:30 in the evening"
        if minute == 45 and book.quarter_to_is_clear(hour):  # 16:45 is "quarter to 5" in the afternoon or evening
            forms.add(f"quarter to {(hour + 1) % 12 or 12} {book.period(hour)}")
        if (hour, minute) == (11, 45):  # "quarter to 12" alone is unclear; these are not
            forms |= {"quarter to noon", "quarter to midday", "quarter to 12 in the morning"}
        if (hour, minute) == (12, 0):
            forms.add("12 o'clock in the afternoon")
        if hour == 12 and minute in (15, 30):  # "quarter past noon", "half past midday"
            part = "quarter" if minute == 15 else "half"
            forms |= {f"{part} past noon", f"{part} past midday"}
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
            for line in Path(path).read_text(encoding="utf-8").splitlines():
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
