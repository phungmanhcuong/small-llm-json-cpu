"""The data files. (The full version's support/data.py also makes the practice data: make_data.py at the top of the
repo.)

    JsonlFile       read a data file (one JSON object per line)
"""
import json
from pathlib import Path

from smalljson.parts.data.task import Example


class JsonlFile:
    """A data file with one JSON object per line, such as {"message": "...", "answer": {...}}."""

    def __init__(self, path):
        self.path = Path(path)

    def rows(self):
        with open(self.path, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def examples(self):
        return [Example.from_dict(row) for row in self.rows()]
