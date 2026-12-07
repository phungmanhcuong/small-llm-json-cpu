"""Reading and writing .safetensors weight files with plain Python and NumPy (no safetensors package).

The format is simple:
    8 bytes      the length of the header (a little-endian unsigned number)
    header       JSON: for every tensor its number type, shape, and where its bytes are
    data         all the tensors' bytes, one after another, with no gaps
"""
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from smalljson.math.bfloat16 import from_bfloat16, to_bfloat16

# The number types of the format. "BF16" (bfloat16) has no NumPy type: its 16-bit patterns are read as whole
# numbers (uint16) and turned into 32-bit floats exactly (engine/bfloat16.py).
DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64,
          "I32": np.int32, "I16": np.int16, "I8": np.int8, "U64": np.uint64, "U32": np.uint32, "U16": np.uint16,
          "U8": np.uint8, "BOOL": np.bool_}
NAMES = {np.dtype(kind): name for name, kind in DTYPES.items() if name != "BF16"}


class SafetensorsFile:
    """One .safetensors file: read() gives {name: NumPy array}, write() stores such a dict."""

    def __init__(self, path):
        if sys.byteorder != "little":
            raise RuntimeError("safetensors stores little-endian numbers; this reader assumes a little-endian CPU")
        self.path = Path(path)

    def header(self):
        with open(self.path, "rb") as stream:
            return self.read_header(stream)

    def read_header(self, stream):
        """The 8-byte length, then the JSON header; both checked against the file's real size. The optional
        "__metadata__" entry must map text to text, as the safetensors package requires."""
        file_size = self.path.stat().st_size
        start = stream.read(8)
        size = struct.unpack("<Q", start)[0] if len(start) == 8 else None
        raw = stream.read(size) if size is not None and size <= min(file_size - 8, 100_000_000) else b""
        if size is None or len(raw) != size or not raw.startswith(b"{"):  # "{": the header must be a JSON object
            raise ValueError(f"{self.path}: not a complete safetensors file")
        header = json.loads(raw, object_pairs_hook=self.no_repeated_names)
        metadata = header.get("__metadata__")
        if metadata is None:  # missing, or written as null: no notes (the safetensors package reads both that way)
            metadata = {}
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for kv in metadata.items() for v in kv):
            raise ValueError(f"{self.path}: __metadata__ must map text to text")
        return header

    @staticmethod
    def no_repeated_names(pairs):
        """The header as a dict, refusing a name written twice: Python's JSON reader would keep only the last one,
        and the format does not allow it."""
        names = [name for name, _ in pairs]
        if len(set(names)) < len(names):
            raise ValueError("a name appears twice in the safetensors header")
        return dict(pairs)

    def read(self):
        """Every tensor of the file, as NumPy arrays. A bfloat16 tensor becomes a new 32-bit array. The others
        share one block of memory with the whole file, so keeping any one of them keeps the whole file in memory
        (models copy the numbers into their own weights, which is fine). To change one in place, copy it first:
        writing to it would change the shared block (only its own part of it: the tensors never overlap)."""
        with open(self.path, "rb") as stream:
            header = self.read_header(stream)
            # A bytearray, not bytes: it can be filled in place (readinto), and NumPy then makes writable arrays.
            data = bytearray(self.path.stat().st_size - stream.tell())
            if stream.readinto(data) != len(data):
                raise ValueError(f"{self.path}: the file is shorter than expected")
        places = {name: info for name, info in header.items() if name != "__metadata__"}
        self.check_places(places, len(data))
        return {name: self.array(data, info) for name, info in places.items()}

    def check_places(self, places, size):
        """1. Each tensor's place fits its number type and shape. 2. In file order, each tensor starts exactly
        where the last one ended, and together they fill the data."""
        for name, info in places.items():
            if info.get("dtype") not in DTYPES:
                raise ValueError(f"{self.path}: tensor {name} has the number type {info.get('dtype')!r}, "
                                 "which this reader does not know")
            begin, end = info["data_offsets"]
            item = np.dtype(DTYPES[info["dtype"]]).itemsize
            if min(info["shape"], default=0) < 0 or not 0 <= begin <= end <= size or \
                    end - begin != math.prod(info["shape"]) * item:
                raise ValueError(f"{self.path}: tensor {name} does not fit its place in the file")
        cursor = 0
        for begin, end in sorted(info["data_offsets"] for info in places.values()):
            if begin != cursor:
                raise ValueError(f"{self.path}: the tensors overlap, leave gaps, or do not fill the file")
            cursor = end
        if cursor != size:
            raise ValueError(f"{self.path}: the tensors overlap, leave gaps, or do not fill the file")

    @staticmethod
    def array(data, info):
        """One tensor, read straight from `data` (a view, not a copy), or turned into 32-bit floats if bfloat16."""
        kind = np.dtype(DTYPES[info["dtype"]])
        begin, end = info["data_offsets"]
        values = np.frombuffer(data, dtype=kind, count=(end - begin) // kind.itemsize, offset=begin)
        values = values.reshape(info["shape"])
        return from_bfloat16(values) if info["dtype"] == "BF16" else values

    def write(self, tensors, metadata=None, bfloat16=False):
        """tensors: {name: NumPy array}. bfloat16=True stores every floating-point tensor in 16 bits (rounded to
        the nearest), which halves the file: the release models are stored this way.

        Bigger number types come first, so every tensor starts at a multiple of its own size (aligned reads). The
        file is written under a temporary name and then renamed, so a failed write never leaves half a file.
        metadata: notes saved with the weights; the format allows only text, both as keys and as values."""
        metadata = {"format": "pt"} if metadata is None else metadata
        if "__metadata__" in tensors or not all(isinstance(v, str) for kv in metadata.items() for v in kv):
            raise ValueError("no tensor may be called __metadata__, and metadata must map text to text")
        shared = self.sharing_memory(tensors)
        if shared:
            raise ValueError(f"{shared[0]} and {shared[1]} share memory (a tied weight?): save only one of them")
        stored = {}  # name: (format name, array of what goes into the file)
        for name, values in tensors.items():
            values = np.asarray(values)
            if bfloat16 and np.issubdtype(values.dtype, np.floating):
                stored[name] = ("BF16", to_bfloat16(values))
            elif values.dtype not in NAMES:
                raise ValueError(f"{name}: numbers of type {values.dtype} cannot be stored in a safetensors file")
            else:
                stored[name] = (NAMES[values.dtype], np.asarray(values, order="C"))  # one block (not
                # np.ascontiguousarray, which turns a single number, shape (), into a list, shape (1,))
        items = sorted(stored.items(), key=lambda item: (-item[1][1].itemsize, item[0]))
        header, offset = {"__metadata__": metadata}, 0
        for name, (kind, values) in items:
            header[name] = {"dtype": kind, "shape": list(values.shape), "data_offsets": [offset, offset + values.nbytes]}
            offset += values.nbytes
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)  # pad the header, so the data starts at a multiple of 8
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.", delete=False) as stream:
            part = Path(stream.name)
        try:
            with open(part, "wb") as out:
                out.write(struct.pack("<Q", len(text)) + text)
                for _, (_, values) in items:
                    out.write(values.tobytes())
            part.replace(self.path)
        finally:
            part.unlink(missing_ok=True)

    @staticmethod
    def sharing_memory(tensors):
        """Two names whose arrays use some of the same memory, such as a tied weight saved under both of its
        names, or None. The safetensors package refuses to save those: the file would hold two copies, and
        reading it back would give two separate tensors. Like that package, this compares each array's span of
        memory, from its first byte to its last: two halves of a table are fine, but slices that take turns,
        such as x[::2] and x[1::2], count as sharing.

        Where does an array's last byte sit? A (3, 4) table of 4-byte numbers has "strides" (16, 4): the next row
        starts 16 bytes later, the next column 4 bytes later. Its last number is 2 * 16 + 3 * 4 = 44 bytes after
        its first, so the table covers bytes 0 to 47. A reversed list of 3 such numbers, x[::-1], starts at its
        last number (byte 8) and steps back 4 bytes at a time: it covers bytes 8 - 2 * 4 = 0 to 8 + 4 = 12."""
        # Every value is turned into an array first, and all are kept until the end. A value that is not an array
        # yet (a list, or a single number) becomes a new, temporary array; once freed, its memory could go to the
        # next one, at the same address, and the two would look shared.
        arrays = [(name, np.asarray(values)) for name, values in tensors.items()]
        spans = []  # (first byte, one past the last byte, name) of every array
        for name, values in arrays:
            if values.size:
                start = values.__array_interface__["data"][0]
                steps = [(size - 1) * stride for size, stride in zip(values.shape, values.strides)]
                low = start + sum(step for step in steps if step < 0)  # a reversed array runs backwards
                high = start + sum(step for step in steps if step > 0) + values.itemsize
                spans.append((low, high, name))
        end, owner = None, None
        for low, high, name in sorted(spans):  # in memory order
            if end is not None and low < end:  # starts before the last span ended: they overlap
                return owner, name
            if end is None or high > end:
                end, owner = high, name
        return None
