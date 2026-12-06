"""How a message can say each part of an answer: the action, the number, the item, the day and the time."""

VERBS = {
    "pickup": ("pick up", "collect", "come and get", "grab"),
    "delivery": ("deliver", "drop off", "bring", "send over"),
    "return": ("return", "send back", "take back"),
    "cancel": ("cancel the pickup of", "cancel the delivery of", "call off the order of"),
}
PLACE_WORDS = {"pickup": ("from", "at"), "delivery": ("to", "at"), "return": ("to", "from"), "cancel": ("at", "for")}
PLURALS = {"box": "boxes", "envelope": "envelopes", "parcel": "parcels", "bag": "bags", "pallet": "pallets"}
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")


class Phrasebook:
    """All the ways the code-written data may say a value; the data maker picks from these lists. The Gemini
    checker (gemini.py) uses the time and number lists too, and adds wider word lists of its own for actions,
    days and urgency, because people write in more ways than the data maker does."""

    @staticmethod
    def verbs(action):
        return VERBS[action]

    @staticmethod
    def place_words(action):
        """The small word before the place: "from North Gate" for a pickup, "to North Gate" for a delivery."""
        return PLACE_WORDS[action]

    @staticmethod
    def plural(item):
        return PLURALS[item]

    @staticmethod
    def item_word(item, number):
        return item if number == 1 else PLURALS[item]

    @staticmethod
    def period(hour):
        """The part of the day a 24-hour hour falls in."""
        return "in the morning" if hour < 12 else ("in the afternoon" if hour < 17 else "in the evening")

    @staticmethod
    def time_phrases(hour, minute):
        """Every way a message may say the 24-hour time hour:minute ("17:30" -> "half past 5 in the evening").
        AnswerSampler.QUARTER_TO_HOURS (data.py) follows the same "never quarter to 12" rule, and the Gemini
        checker's time_forms (gemini.py) starts from this list and adds more ways people write times."""
        h12 = hour % 12 or 12
        ampm = "am" if hour < 12 else "pm"
        out = [f"{hour:02d}:{minute:02d}"]
        if minute == 0:
            out += [f"{h12} {ampm}", f"{h12}{ampm}"]
            out += ["noon", "midday"] if hour == 12 else [f"{h12} o'clock {Phrasebook.period(hour)}"]
        else:
            out += [f"{h12}:{minute:02d} {ampm}", f"{h12}:{minute:02d}{ampm}"]
        if minute == 15:
            out.append(f"quarter past {h12} {Phrasebook.period(hour)}")
        if minute == 30:
            out.append(f"half past {h12} {Phrasebook.period(hour)}")
        if minute == 45 and hour + 1 != 12:  # "quarter to 12" would be ambiguous, so it is never used
            out.append(f"quarter to {(hour + 1) % 12 or 12} {Phrasebook.period(hour + 1)}")
        return out

    @staticmethod
    def quantity_phrases(number):
        """Digits, words, and two special forms: 12 is also "a dozen", 1 is also "a" or "a single"."""
        out = [str(number), NUMBER_WORDS[number]]
        if number == 12:
            out.append("a dozen")
        if number == 1:
            out += ["a", "a single"]
        return out

    @staticmethod
    def day_phrases(day):
        if day == "today":
            return ["today", "later today"]
        if day == "tomorrow":
            return ["tomorrow", "tmrw"]
        return [f"on {day}", f"this {day}", day, f"on {day[:3]}"]
