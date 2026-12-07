"""KVCache: what attention worked out for the tokens already read, kept while the model writes."""

from smalljson.parts.layers import functions as F


class CacheEntry:
    """The keys and values that one layer pass made for every token so far: (batch, 3, tokens so far, 64) each."""

    def __init__(self):
        self.keys = self.values = None

    def add(self, keys, values):
        """Adds the new tokens' keys and values after the stored ones, and returns them all."""
        if self.keys is not None:
            keys, values = F.cat((self.keys, keys), axis=2), F.cat((self.values, values), axis=2)
        self.keys, self.values = keys, values
        return keys, values

    def length(self):
        return 0 if self.keys is None else self.keys.shape[2]


class KVCache:
    """The keys and values of every token so far. With it, each new token of an answer needs one short step
    through the model, not a run over the whole text again.

    Each layer pass has its own numbered entry. The dense layers use entries 0 to 29, their own layer numbers. A
    model that runs a layer a second time gives that pass an entry of its own (30 and up), so it never overwrites
    the keys and values of the first run (looped/model.py)."""

    def __init__(self):
        self.entries = {}

    def entry(self, number):
        if number not in self.entries:
            self.entries[number] = CacheEntry()
        return self.entries[number]

    def length(self):
        """How many tokens are stored already."""
        return self.entries[0].length() if 0 in self.entries else 0
