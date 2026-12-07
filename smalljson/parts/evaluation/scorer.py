"""StrictScorer: does an answer match exactly?"""
import json

from smalljson.parts.data.prompt import PromptFormat
from smalljson.parts.data.task import FIELDS


class StrictScorer:
    """Right means: exactly one JSON object, the same 7 fields, and each value equal in value and in type."""

    def __init__(self, prompt_format=None):
        self.format = prompt_format or PromptFormat()

    def parse(self, text):
        """The answer must be one JSON object and nothing else: extra words around it make it invalid, and so do
        a field written twice and the non-standard values NaN and Infinity. The text is cut at the end token
        first; that is harmless on text that was already cut, so raw model text works too."""
        try:
            value = json.loads(self.format.answer_part(text), object_pairs_hook=self.no_repeated_fields,
                               parse_constant=self.no_special_numbers)
        except ValueError:  # json.JSONDecodeError is a ValueError too
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def no_repeated_fields(pairs):
        names = [name for name, _ in pairs]
        if len(names) != len(set(names)):
            raise ValueError("a field is written twice")
        return dict(pairs)

    @staticmethod
    def no_special_numbers(name):
        raise ValueError(f"{name} is not standard JSON")

    @staticmethod
    def same(got, right):
        """Equal value and equal type: in Python 1 == True, but 1 is not a right answer for true."""
        return type(got) is type(right) and got == right

    def score(self, answers, outputs):
        """answers: the right answers as dicts. outputs: what the model wrote, one text per answer."""
        if not answers:
            raise ValueError("nothing to score")
        exact, valid, fields = 0, 0, dict.fromkeys(FIELDS, 0)
        for answer, output in zip(answers, outputs, strict=True):  # strict: a missing output is an error
            got = self.parse(output)  # None if the output is not exactly one JSON object
            valid += got is not None
            if got is None:
                got = {}  # an invalid output gets no field right
            exact += set(got) == set(answer) and all(self.same(got[k], v) for k, v in answer.items())
            for name in FIELDS:
                fields[name] += name in got and self.same(got[name], answer[name])
        n = len(answers)
        return {"rows": n, "exact": exact / n, "valid_json": valid / n, "fields": {k: v / n for k, v in fields.items()}}
