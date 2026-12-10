"""Text <-> token numbers, the way SmolLM2's tokenizer works: "byte-level BPE", the design GPT-2 introduced.

How a text becomes token numbers:
  1. Special tokens such as <|im_start|> are cut out first. Each one is a single token.
  2. The rest is cut into pieces: words, numbers, punctuation, spaces. A word keeps the one space in front of it
     (" boxes"), and every digit is a piece of its own.
  3. Each piece is turned into bytes (UTF-8), and each byte into one visible character. So any text works, even
     emoji. (Almost: SmolLM2's vocabulary lacks 21 of the 256 byte characters, 6 rare control bytes such as
     0x04 and 15 bytes that ordinary text never uses. Like Hugging Face's tokenizer, this one drops them.)
  4. BPE: in each piece, the two neighbours whose pair comes first in the merge list are joined, again and again,
     until no pair is on the list. Each part that is left is one token.
Decoding runs the steps backwards: token -> visible characters -> bytes -> text.
"""
import re
import unicodedata
from itertools import pairwise


class ByteAlphabet:
    """The 256 visible characters that stand for the 256 possible byte values (GPT-2's "bytes_to_unicode").

    Printable bytes stand for themselves ("a" is "a"). The others move to unused characters, so the space byte is
    shown as "Ġ" and the newline byte as "Ċ". The merge list and the vocabulary are written in these characters."""

    def __init__(self):
        printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
        self.char_of = {}
        moved = 0
        for byte in range(256):
            if byte in printable:
                self.char_of[byte] = chr(byte)
            else:
                self.char_of[byte] = chr(256 + moved)
                moved += 1
        self.byte_of = {char: byte for byte, char in self.char_of.items()}

    def to_chars(self, data):
        return "".join(self.char_of[byte] for byte in data)

    def to_bytes(self, chars):
        """The bytes a token stands for. Every character of a normal token is in the alphabet. A token with any
        other character stands for its own UTF-8 text. (SmolLM2's special tokens, such as <|im_end|>, are plain
        ASCII, whose characters are in the alphabet and stand for themselves, so either way gives the same.)"""
        if all(char in self.byte_of for char in chars):
            return bytes(self.byte_of[char] for char in chars)
        return chars.encode("utf-8")


class PieceSplitter:
    """Step 2: cut text into pieces with GPT-2's rules. At each position the first rule that fits wins:

        1. 's 't 're 've 'm 'll 'd        (lower case only)
        2. an optional space, then letters
        3. an optional space, then numbers (with split_digits, the digits were cut apart before these rules run,
           so a space before a digit stays a piece of its own: "at 12" -> "at", " ", "1", "2")
        4. an optional space, then other symbols (punctuation, emoji, ...)
        5. a run of white space; if a word follows, its last space is left to go in front of that word

    GPT-2 writes these rules as one regular expression that needs the `regex` package. Plain Python is enough."""

    CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")

    def __init__(self, split_digits=True):
        self.split_digits = split_digits

    def split(self, text):
        """The pieces of a text, in order. With split_digits, every digit is cut out first ("12" -> "1", "2")."""
        chunks = self.digit_chunks(text) if self.split_digits else [text]
        return [piece for chunk in chunks for piece in self.rule_pieces(chunk)]

    @staticmethod
    def kind(char):
        """"S" white space, "L" letter, "N" number (from Unicode's character groups), "O" anything else:
        punctuation, symbols, emoji, accent marks."""
        if char.isspace() and char not in "\x1c\x1d\x1e\x1f":  # Unicode White_Space (Python also counts \x1c-\x1f)
            return "S"
        group = unicodedata.category(char)[0]
        return group if group in "LN" else "O"

    def digit_chunks(self, text):
        """Before the rules, every digit becomes a chunk of its own: "at 12:45" -> "at ", "1", "2", ":", "4", "5"."""
        chunks, current = [], ""
        for char in text:
            if self.kind(char) == "N":
                if current:
                    chunks.append(current)
                chunks.append(char)
                current = ""
            else:
                current += char
        return chunks + [current] if current else chunks

    def rule_pieces(self, text):
        pieces, i = [], 0
        while i < len(text):
            end = self.contraction_end(text, i)  # each rule returns where its piece ends, or None if it does not fit
            if end is None:
                end = self.run_end(text, i)
            if end is None:
                end = self.space_end(text, i)  # rule 5 always fits: the character at i is white space by now
            pieces.append(text[i:end])
            i = end
        return pieces

    def contraction_end(self, text, i):
        """Rule 1: a contraction such as 's or 'll."""
        for contraction in self.CONTRACTIONS:
            if text.startswith(contraction, i):
                return i + len(contraction)
        return None

    def run_end(self, text, i):
        """Rules 2 to 4: an optional space, then a run of letters, of numbers, or of other characters."""
        start = i + 1 if text[i] == " " and i + 1 < len(text) else i
        kind = self.kind(text[start])
        if kind == "S":
            return None
        end = start + 1
        while end < len(text) and self.kind(text[end]) == kind:
            end += 1
        return end

    def space_end(self, text, i):
        """Rule 5: a run of white space. If something else follows, the run's last white-space character is left
        out of the run: a plain space then goes in front of the next word (rules 2-4), and any other one, such as
        a newline, becomes a piece of its own. For example, "a  \\n b" gives "a", "  \\n", " b": the run of two
        spaces, a newline and a space keeps all but its last space, which goes in front of "b"."""
        end = i + 1
        while end < len(text) and self.kind(text[end]) == "S":
            end += 1
        if end < len(text) and end - i > 1:
            end -= 1
        return end


class ByteLevelBPETokenizer:
    """Turns text into token numbers and back, from a Hugging Face tokenizer.json file. Its special tokens (the
    file's "added_tokens") are matched exactly, before any other step, and are never cut into pieces.

    split_digits: cut every digit apart before the other rules ("123" -> "1", "2", "3"; without it: "123")."""

    def __init__(self, vocab, merges, added_tokens, split_digits=True):
        self.vocab = vocab  # token text -> number
        self.ranks = {pair: rank for rank, pair in enumerate(merges)}  # a lower rank is joined first
        self.added_tokens = added_tokens  # the file's "added_tokens": text -> number (SmolLM2's 17 are all special)
        self.token_of = {number: token for token, number in {**vocab, **added_tokens}.items()}
        self.alphabet = ByteAlphabet()
        self.splitter = PieceSplitter(split_digits)
        longest_first = sorted(added_tokens, key=len, reverse=True)
        self.added_pattern = re.compile("(" + "|".join(map(re.escape, longest_first)) + ")") if added_tokens else None
        self.cache = {}

    @classmethod
    def from_spec(cls, spec, split_digits=None, path="tokenizer.json"):
        """From the contents of a tokenizer.json (support/checkpoint.py reads the file; path is for error
        messages). split_digits=None follows the file. False copies the transformers library (version 5), which
        skips the file's digit step, so "12" stays one piece; lesson 3 ("A real-world surprise") shows where
        that matters."""
        model = spec["model"]
        if model["type"] != "BPE" or spec.get("normalizer") or model.get("byte_fallback"):
            raise ValueError(f"{path}: only byte-level BPE without a normalizer is supported (SmolLM2's kind)")
        steps = spec["pre_tokenizer"]
        steps = steps["pretokenizers"] if steps["type"] == "Sequence" else [steps]
        names = [step["type"] for step in steps]
        if names not in (["ByteLevel"], ["Digits", "ByteLevel"]) or steps[-1].get("add_prefix_space") or \
                not steps[-1].get("use_regex", True):
            raise ValueError(f"{path}: unsupported pre-tokenizer steps {names}")
        if names[0] == "Digits" and not steps[0].get("individual_digits"):
            raise ValueError(f"{path}: the Digits step must split every digit")
        # Settings that change the token numbers or the decoded text in Hugging Face, and that this class does not
        # copy. SmolLM2's file has none of them.
        unsupported = [key for key in ("unk_token", "dropout", "ignore_merges", "continuing_subword_prefix",
                                       "end_of_word_suffix") if model.get(key)]
        if not cls.post_processor_adds_nothing(spec.get("post_processor")):
            unsupported.append("post_processor")
        if (spec.get("decoder") or {}).get("type") != "ByteLevel":
            unsupported.append("decoder")
        if unsupported:
            raise ValueError(f"{path}: settings this tokenizer does not support: {', '.join(unsupported)}")
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        flags = ("lstrip", "rstrip", "single_word", "normalized")
        if any(token.get(flag) for token in spec["added_tokens"] for flag in flags):
            raise ValueError(f"{path}: special tokens with {', '.join(flags)} are not supported")
        # Every added token is matched whole, as in Hugging Face. SmolLM2's 17 are all marked "special".
        added = {token["content"]: token["id"] for token in spec["added_tokens"]}
        if split_digits is None:
            split_digits = names[0] == "Digits"
        return cls(model["vocab"], merges, added, split_digits)

    @staticmethod
    def post_processor_adds_nothing(processor):
        """Hugging Face's post-processor can add tokens around the text, such as a start token. This class adds
        none, so it accepts only a post-processor that adds nothing: none at all; ByteLevel, which changes only the
        character positions it reports; or a template that is just the text itself. The transformers library
        writes that last one when it saves SmolLM2's tokenizer, so the v0.1.0 release models have it."""
        kind = (processor or {}).get("type", "ByteLevel")
        if kind == "ByteLevel":
            return True
        just_the_text = [{"Sequence": {"id": "A", "type_id": 0}}]
        return kind == "TemplateProcessing" and processor.get("single") == just_the_text and \
            not processor.get("special_tokens")

    def token_id(self, token):
        return self.added_tokens.get(token, self.vocab.get(token))

    def encode(self, text):
        ids = []
        parts = self.added_pattern.split(text) if self.added_pattern else [text]
        for part in parts:  # step 1: special tokens stay whole
            if part in self.added_tokens:
                ids.append(self.added_tokens[part])
            elif part:
                for piece in self.splitter.split(part):  # step 2
                    ids += [self.vocab[token] for token in self.bpe(piece)]
        return ids

    def bpe(self, piece):
        """Steps 3 and 4 for one piece. Returns its tokens, as text, in a tuple: the result is kept for the next
        time, and a tuple cannot be changed by accident."""
        if piece not in self.cache:
            self.cache[piece] = tuple(self.merge_steps(piece)[-1])
        return self.cache[piece]

    def merge_steps(self, piece):
        """Every stage of step 4 for one piece, from single byte characters to the final tokens. Only the last
        stage is needed to tokenize; the others are kept so you can watch BPE work (see lesson 3)."""
        # Step 3. A byte whose character is not in the vocabulary is dropped before any joining, as Hugging Face
        # does when the file has no "unk_token": its neighbours then meet and may be joined.
        parts = [char for char in self.alphabet.to_chars(piece.encode("utf-8")) if char in self.vocab]
        stages = [parts]
        while len(parts) > 1:  # step 4: join the best pair everywhere it appears, then look again
            ranks = [self.ranks.get(pair, len(self.ranks)) for pair in pairwise(parts)]
            best = min(ranks)
            if best == len(self.ranks):
                break
            first, second = parts[ranks.index(best)], parts[ranks.index(best) + 1]
            joined, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == first and parts[i + 1] == second:
                    joined.append(first + second)
                    i += 2
                else:
                    joined.append(parts[i])
                    i += 1
            parts = joined
            stages.append(parts)
        return stages

    def decode(self, ids):
        # Like Hugging Face's decoder, this also turns a special token's characters into bytes when it can. That is
        # right for SmolLM2's special tokens, which are plain ASCII, but would garble one such as "café".
        data = b"".join(self.alphabet.to_bytes(self.token_of[number]) for number in ids)
        return data.decode("utf-8", errors="replace")
