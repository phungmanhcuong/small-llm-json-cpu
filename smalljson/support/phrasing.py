"""How a message can say each part of an answer: the action, the number, the item, the day and the time."""
from typing import ClassVar


class Phrasebook:
    """All the ways the code-written data may say a value; the data maker picks from these lists. The Gemini
    checker (gemini.py) uses the time and number lists too, and adds wider word lists of its own for actions,
    days and urgency, because people write in more ways than the data maker does.

    The word lists belong to the class (ClassVar: one copy, shared by every Phrasebook)."""

    VERB_CHOICES: ClassVar[dict] = {
        "pickup": ("pick up", "collect", "come and get", "grab"),
        "delivery": ("deliver", "drop off", "bring", "send over"),
        "return": ("return", "send back", "take back"),
        "cancel": ("cancel the pickup of", "cancel the delivery of", "call off the order of"),
    }
    PLACE_WORD_CHOICES: ClassVar[dict] = {"pickup": ("from", "at"), "delivery": ("to", "at"), "return": ("to", "from"),
                                   "cancel": ("at", "for")}
    PLURALS: ClassVar[dict] = {"box": "boxes", "envelope": "envelopes", "parcel": "parcels", "bag": "bags",
                               "pallet": "pallets"}
    NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
                    "twenty")

    @classmethod
    def verbs(cls, action):
        return cls.VERB_CHOICES[action]

    @classmethod
    def place_words(cls, action):
        """The small word before the place: "from North Gate" for a pickup, "to North Gate" for a delivery."""
        return cls.PLACE_WORD_CHOICES[action]

    @classmethod
    def plural(cls, item):
        return cls.PLURALS[item]

    @classmethod
    def item_word(cls, item, number):
        return item if number == 1 else cls.PLURALS[item]

    @staticmethod
    def period(hour):
        """The part of the day a 24-hour hour falls in."""
        return "in the morning" if hour < 12 else ("in the afternoon" if hour < 17 else "in the evening")

    @staticmethod
    def quarter_to_is_clear(hour):
        """Whether hour:45 may be said as "quarter to" the next hour. Never for 11:45 or 23:45: "quarter to 12"
        could mean before noon or before midnight. The data maker, this phrasebook and the Gemini checker all
        follow this one rule."""
        return (hour + 1) % 12 != 0

    @classmethod
    def time_phrases(cls, hour, minute):
        """Every way a message may say the 24-hour time hour:minute ("17:30" -> "half past 5 in the evening").
        The Gemini checker's time_forms (gemini.py) starts from this list and adds more ways people write times."""
        h12 = hour % 12 or 12
        ampm = "am" if hour < 12 else "pm"
        out = [f"{hour:02d}:{minute:02d}"]
        if minute == 0:
            out += [f"{h12} {ampm}", f"{h12}{ampm}"]
            out += ["noon", "midday"] if hour == 12 else [f"{h12} o'clock {cls.period(hour)}"]
        else:
            out += [f"{h12}:{minute:02d} {ampm}", f"{h12}:{minute:02d}{ampm}"]
        if minute == 15:
            out.append(f"quarter past {h12} {cls.period(hour)}")
        if minute == 30:
            out.append(f"half past {h12} {cls.period(hour)}")
        if minute == 45 and cls.quarter_to_is_clear(hour):
            out.append(f"quarter to {(hour + 1) % 12 or 12} {cls.period(hour + 1)}")
        return out

    @classmethod
    def quantity_phrases(cls, number):
        """Digits, words, and two special forms: 12 is also "a dozen", 1 is also "a" or "a single"."""
        out = [str(number), cls.NUMBER_WORDS[number]]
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
