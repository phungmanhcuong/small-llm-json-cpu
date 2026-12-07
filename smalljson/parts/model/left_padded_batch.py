"""LeftPaddedBatch: prompts of different lengths as one block, for writing answers."""
import numpy as np


class LeftPaddedBatch:
    """Prompts of different lengths, padded on the left so that every row ends at the same place, where the next
    token goes. (Training pads on the right instead: the padding comes after the text, so the "look back" rule
    already hides it. Here a mask hides it, and nothing ever reads what the padding positions put out.) `real` marks the real tokens; `positions` count only real tokens, so padding does not move them
    (the rotary angles then match those of the prompt alone). Two prompts, [7, 8, 9] and [5, 6], with pad 0:

        ids        [[7, 8, 9], [0, 5, 6]]
        real       [[T, T, T], [F, T, T]]
        positions  [[0, 1, 2], [0, 0, 1]]   (the padding gets 0 too; the mask stops anyone looking at it)

    `positions` always holds the positions of the tokens that go in next: the whole prompt at first, then, after
    each next_step(), one new position per row ([[3], [2]] here)."""

    def __init__(self, prompts, pad_id):
        if not prompts or not all(len(prompt) for prompt in prompts):
            raise ValueError("give at least one prompt, and at least one token in every prompt")
        width = max(map(len, prompts))
        self.ids = np.full((len(prompts), width), pad_id, dtype=np.int64)
        self.real = np.zeros((len(prompts), width), dtype=bool)
        for row, prompt in enumerate(prompts):
            self.ids[row, width - len(prompt):] = prompt
            self.real[row, width - len(prompt):] = True
        self.positions = np.maximum(self.real.cumsum(-1) - 1, 0)

    def first_mask(self):
        """What each token may look at in the first step: True means "may look". Shape (rows, 1, width, width):
        for each row, one line per token; the 1 is there so the same mask works for every attention head. A token
        sees the real tokens up to itself. A padding token sees only itself, because a line with nothing to look
        at would give NaN ("not a number") in the softmax. For one row "pad, A, B":

                   pad    A      B          <- may look at
            pad    True   False  False
            A      False  True   False
            B      False  True   True"""
        width = self.ids.shape[1]
        causal = np.tri(width, dtype=bool)  # (width, width): the past and itself
        to_real = causal & self.real[:, None, :]  # (rows, width, width): ... but only the real tokens of each row
        itself = np.eye(width, dtype=bool)  # (width, width): every token may see itself
        return (to_real | itself)[:, None]  # (rows, 1, width, width): the 1 is for the heads, which share the mask

    def next_step(self):
        """After one new token per row: it is real, and its position is one past the row's last position.
        Returns that position and the mask for the step: shape (rows, 1, 1, tokens so far), True = may look.
        One line per row: the newest token may look at every real token so far, and at itself."""
        self.real = np.concatenate((self.real, np.ones((len(self.real), 1), dtype=bool)), axis=1)
        self.positions = self.positions[:, -1:] + 1
        return self.positions, self.real[:, None, None, :]
