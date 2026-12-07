"""Batcher: which examples go together in each step."""


class Batcher:
    """Endless shuffled batches of examples. Each pass over the data uses a new order; a last batch that is not
    full is skipped."""

    def __init__(self, examples, size, rng):
        if size < 1 or len(examples) < size:
            raise ValueError(f"a batch needs at least 1 example and at most {len(examples)} (got {size})")
        self.examples, self.size, self.rng = examples, size, rng

    def __iter__(self):
        order = list(range(len(self.examples)))
        while True:
            self.rng.shuffle(order)
            for start in range(0, len(order) - self.size + 1, self.size):
                yield [self.examples[i] for i in order[start:start + self.size]]
