"""The job: turn a short delivery request into an Answer with seven fixed fields."""
import json
from dataclasses import asdict, dataclass

FIELDS = ("action", "item", "quantity", "day", "time", "place", "urgent")
ACTIONS = ("pickup", "delivery", "return", "cancel")
ITEMS = ("box", "envelope", "parcel", "bag", "pallet")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "today", "tomorrow")
HOURS = range(8, 20)  # an answer's time is 08:00 to 19:45 ...
MINUTES = (0, 15, 30, 45)  # ... in steps of 15 minutes
QUANTITIES = range(1, 21)  # 1 to 20 items
URGENT_SHARE = 0.3  # about 3 answers in 10 are urgent


@dataclass(frozen=True)
class Answer:
    """The seven fields a message must be turned into. `time` is 24-hour "HH:MM"."""

    action: str
    item: str
    quantity: int
    day: str
    time: str
    place: str
    urgent: bool

    @property
    def hour(self):
        return int(self.time[:2])

    @property
    def minute(self):
        return int(self.time[3:])

    def to_dict(self):
        return asdict(self)  # the fields in their fixed order

    def to_json(self):
        """The exact text the model learns to write: compact JSON, fields in their fixed order."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, values):
        return cls(**{name: values[name] for name in FIELDS})


@dataclass(frozen=True)
class Example:
    """One message and its right answer: a line of a data file. Gemini's messages also carry the id of the
    prompt line they answer."""

    message: str
    answer: Answer
    id: str = None

    def to_dict(self):
        row = {"message": self.message, "answer": self.answer.to_dict()}
        if self.id is not None:
            row["id"] = self.id
        return row

    @classmethod
    def from_dict(cls, row):
        return cls(row["message"], Answer.from_dict(row["answer"]), row.get("id"))
