"""Batch: one training batch, padded on the right."""
from typing import NamedTuple

import numpy as np

NOT_SCORED = -100  # the label of a token the loss ignores (the prompt and the padding)


class Batch(NamedTuple):
    """Token numbers of prompt + answer, padded on the right. Labels copy the answer's numbers and mark the prompt
    and the padding NOT_SCORED. real is True where a token is not padding: it covers the prompt too, while the
    labels score only the answer.

    The model needs no padding mask here: the padding comes after the text, and a token only looks at the tokens
    before it. Only the MoE kind uses `real`, to send no padding to its experts.

    One short row, with the prompt ...JSON:<|im_start|>assistant and the answer {"action"...}<|im_end|>:
        ids     ... assistant \n  {"  action  ...  }   <|im_end|>  <|im_end|>
        labels  ... -100      -100 {"  action  ...  }   <|im_end|>  -100
        real    ... T         T   T   T       ...  T   T           F
    The first <|im_end|> ends the answer and is scored; the second one is padding and is not. In the loss
    (core/training.py), the guess at each place is checked against the label one place to the right."""
    ids: np.ndarray
    labels: np.ndarray
    real: np.ndarray

    def tokens(self):
        """How many tokens are not padding."""
        return int(self.real.sum())

    @classmethod
    def pad(cls, rows, answer_starts, pad_id):
        """rows: the token numbers of each example (prompt, then answer); answer_starts: where each answer begins.
        The padding is the end token, which also appears inside real text (it ends the user's turn and the
        answer). So `real` and the labels are built from each row's length, never from "ids != pad_id", which
        would also hide the answer's own end token, the one that teaches the model to stop."""
        width = max(len(row) for row in rows)
        ids = np.full((len(rows), width), pad_id, dtype=np.int64)
        labels = np.full((len(rows), width), NOT_SCORED, dtype=np.int64)
        real = np.zeros((len(rows), width), dtype=bool)
        for number, (row, start) in enumerate(zip(rows, answer_starts)):
            ids[number, :len(row)] = row
            labels[number, start:len(row)] = row[start:]
            real[number, :len(row)] = True
        return cls(ids, labels, real)
