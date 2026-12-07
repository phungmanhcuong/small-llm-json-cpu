"""Testing a model: does it turn each test message into exactly the right JSON?

    StrictScorer  marks answers: a message counts as right only if the whole JSON matches
    Evaluator     makes the model answer every test message, then scores and saves the answers
"""
import json
import time
from pathlib import Path

from smalljson.parts.data.prompt import PromptFormat
from smalljson.parts.data.task import FIELDS
from smalljson.support.data import JsonlFile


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

    def rescore(self, folder):
        """Score the saved answers of a folder again (no model needed) and write summary_strict.json. Each file
        gets its own entry, so a short trial run's file (predictions_test_new_first10.jsonl) is never mixed into
        the whole test's score."""
        summary = {"rescored_from": str(folder)}
        for path in sorted(Path(folder).glob("predictions_*.jsonl")):
            rows = JsonlFile(path).rows()
            summary[path.stem.removeprefix("predictions_")] = self.score([r["answer"] for r in rows],
                                                                         [r["output"] for r in rows])
        (Path(folder) / "summary_strict.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        return summary


class Evaluator:
    """Makes a model answer test messages, many at a time, and keeps what it wrote. The model's generate() must
    take a list of prompts (token numbers) and return, for each, only the tokens it wrote, ending at the end
    token: LanguageModel.generate does.

    The Evaluator cuts each answer at the end token and notes whether the model wrote one (`finished`, saved only
    to help read mistakes). The StrictScorer accepts the text either cut or not (older saved answers are not),
    and scores only the JSON."""

    def __init__(self, model, tokenizer, batch=32, max_new_tokens=72, shots=(), prompt_format=None):
        if batch < 1:
            raise ValueError("batch must be at least 1")
        self.model, self.tokenizer = model, tokenizer
        self.batch, self.max_new_tokens = batch, max_new_tokens
        self.shots = list(shots)  # worked examples, for the untrained model only
        self.format = prompt_format or PromptFormat()
        self.scorer = StrictScorer(self.format)
        self.end_id = tokenizer.token_id(self.format.END)

    def prompt(self, message):
        return self.format.prompt_with_examples(message, self.shots) if self.shots else self.format.prompt(message)

    def answers(self, messages):
        """What the model writes for each message (the text before its end token)."""
        return [text for text, _ in self.answers_and_endings(messages)]

    def answers_and_endings(self, messages):
        """For each message: what the model wrote, and whether it finished by writing the end token (if not, it
        ran out of room at max_new_tokens). `finished` is saved to help read mistakes; the score looks only at the
        text, as in version 0.1, so the published scores stay comparable."""
        self.model.eval()  # test mode, the mirror of Trainer.train_step, which switches training mode on
        prompts = [self.tokenizer.encode(self.prompt(message)) for message in messages]
        outputs = []
        for start in range(0, len(prompts), self.batch):
            # SmolLM2 has no padding token, so the end token also fills the padding. That is safe: the mask hides
            # the padding, and generate() stops a row only on the tokens it writes, never on the prompt's padding.
            batch = prompts[start:start + self.batch]
            written = self.model.generate(batch, end_id=self.end_id, pad_id=self.end_id,
                                          max_new_tokens=self.max_new_tokens)
            assert len(written) == len(batch)  # one answer per prompt, so the answers line up with the messages
            # generate() returns each row's tokens up to and including its end token, and nothing after it (no
            # padding), so "the last token is the end token" means the model finished.
            outputs += [(self.format.answer_part(self.tokenizer.decode(ids)), bool(ids) and ids[-1] == self.end_id)
                        for ids in written]
        return outputs

    @staticmethod
    def output_name(path, limit=0):
        """The name a test's answers are saved under: a short trial run gets its own name, so it can never be
        mistaken for the whole test (predictions_test_new_first10.jsonl, not predictions_test_new.jsonl)."""
        return Path(path).stem + (f"_first{limit}" if limit else "")

    def test_file(self, path, out_folder, limit=0):
        """Answers the messages of a test file, saves predictions_<name>.jsonl, and returns the scores. limit 0 means
        every row; a positive limit, the first `limit` rows."""
        if limit < 0:
            raise ValueError("limit must be 0 (every row) or more")
        examples = JsonlFile(path).examples()[:limit or None]
        started = time.monotonic()
        outputs = self.answers_and_endings([e.message for e in examples])
        result = self.scorer.score([e.answer.to_dict() for e in examples], [text for text, _ in outputs])
        result["seconds"] = round(time.monotonic() - started, 1)
        JsonlFile(Path(out_folder) / f"predictions_{self.output_name(path, limit)}.jsonl").write_rows(
            {"message": e.message, "answer": e.answer.to_dict(), "output": output, "finished": finished}
            for e, (output, finished) in zip(examples, outputs))
        return result
