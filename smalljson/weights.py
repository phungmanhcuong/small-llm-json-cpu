"""Reading and writing .safetensors weight files with plain Python and PyTorch (no safetensors package).

The format is simple:
    8 bytes      the length of the header (a little-endian unsigned number)
    header       JSON: for every tensor its number type, shape, and where its bytes are
    data         all the tensors' bytes, one after another, with no gaps
"""
import ctypes
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import torch

DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool}
NAMES = {dtype: name for name, dtype in DTYPES.items()}


class SafetensorsFile:
    """One .safetensors file: read() gives {name: tensor}, write() stores such a dict."""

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
        header = json.loads(raw)
        metadata = header.get("__metadata__")
        if metadata is None:  # missing, or written as null: no notes (the safetensors package reads both that way)
            metadata = {}
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for kv in metadata.items() for v in kv):
            raise ValueError(f"{self.path}: __metadata__ must map text to text")
        return header

    def read(self):
        """Every tensor of the file. They share one block of memory with the whole file, so keeping any one of them
        keeps the whole file in memory (models copy the numbers into their own weights, which is fine). To change
        a tensor in place, .clone() it first: writing to one view would change the shared block."""
        with open(self.path, "rb") as stream:
            header = self.read_header(stream)
            # A bytearray, not bytes: it can be filled in place (readinto), and PyTorch only makes tensors without
            # a warning from memory that may be written to.
            data = bytearray(self.path.stat().st_size - stream.tell())
            if stream.readinto(data) != len(data):
                raise ValueError(f"{self.path}: the file is shorter than expected")
        places = {name: info for name, info in header.items() if name != "__metadata__"}
        for name, info in places.items():  # 1. each tensor's place fits its number type and shape
            begin, end = info["data_offsets"]
            item = torch.empty((), dtype=DTYPES[info["dtype"]]).element_size()
            if min(info["shape"], default=0) < 0 or not 0 <= begin <= end <= len(data) or \
                    end - begin != math.prod(info["shape"]) * item:
                raise ValueError(f"{self.path}: tensor {name} does not fit its place in the file")
        cursor = 0  # 2. in file order, each tensor starts exactly where the last one ended, and together they fill it
        for begin, end in sorted(info["data_offsets"] for info in places.values()):
            if begin != cursor:
                raise ValueError(f"{self.path}: the tensors overlap, leave gaps, or do not fill the file")
            cursor = end
        if cursor != len(data):
            raise ValueError(f"{self.path}: the tensors overlap, leave gaps, or do not fill the file")
        return {name: self.view(data, info) for name, info in places.items()}  # 3. only then, make the tensors

    @staticmethod
    def view(data, info):
        """One tensor that reads its numbers straight from `data`: a view, not a copy, so writing to the tensor
        would change `data`. An empty tensor gets its own (empty) memory."""
        dtype, (begin, end) = DTYPES[info["dtype"]], info["data_offsets"]
        count = (end - begin) // torch.empty((), dtype=dtype).element_size()
        if count == 0:
            return torch.empty(info["shape"], dtype=dtype)
        return torch.frombuffer(data, dtype=dtype, count=count, offset=begin).reshape(info["shape"])

    def write(self, tensors, metadata=None):
        """Bigger number types first, so every tensor starts at a multiple of its own size (aligned reads). The file
        is written under a temporary name and then renamed, so a failed write never leaves half a file.
        metadata: notes saved with the weights; the format allows only text, both as keys and as values."""
        metadata = {"format": "pt"} if metadata is None else metadata
        if "__metadata__" in tensors or not all(isinstance(v, str) for kv in metadata.items() for v in kv):
            raise ValueError("no tensor may be called __metadata__, and metadata must map text to text")
        shared = self.sharing_memory(tensors)
        if shared:
            raise ValueError(f"{shared[0]} and {shared[1]} share memory (a tied weight?): save only one of them")
        items = sorted(tensors.items(), key=lambda item: (-item[1].element_size(), item[0]))
        header, offset = {"__metadata__": metadata}, 0
        for name, tensor in items:
            size = tensor.numel() * tensor.element_size()
            header[name] = {"dtype": NAMES[tensor.dtype], "shape": list(tensor.shape),
                            "data_offsets": [offset, offset + size]}
            offset += size
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)  # pad the header, so the data starts at a multiple of 8
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.", delete=False) as stream:
            part = Path(stream.name)
        try:
            with open(part, "wb") as out:
                out.write(struct.pack("<Q", len(text)) + text)
                for _, tensor in items:
                    out.write(self.raw_bytes(tensor))
            part.replace(self.path)
        finally:
            part.unlink(missing_ok=True)

    @staticmethod
    def raw_bytes(tensor):
        """The tensor's numbers as bytes, read straight from memory: data_ptr() is the address of its first byte.
        So the tensor must be on the CPU and in one block (a slice or a transposed tensor can be spread out;
        contiguous() makes one block). This needs no NumPy, which this project does not use and which has no
        bfloat16 type anyway."""
        tensor = tensor.detach().cpu().contiguous()  # kept in this variable, so its memory stays valid while read
        return ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size())

    @staticmethod
    def sharing_memory(tensors):
        """Two names whose tensors use some of the same memory, such as a tied weight saved under both of its
        names, or None. The safetensors package refuses to save those: the file would hold two copies, and
        reading it back would give two separate tensors. Like that package, this compares each tensor's span of
        memory, from its first byte to its last: two halves of a table are fine, but slices that take turns,
        such as x[::2] and x[1::2], count as sharing. Tensors on different devices never share memory."""
        spans = []  # (device, first byte, one past the last byte, name) of every tensor
        for name, tensor in tensors.items():
            if tensor.numel():
                reach = sum((size - 1) * step for size, step in zip(tensor.shape, tensor.stride()))
                start = tensor.data_ptr()
                spans.append((str(tensor.device), start, start + (reach + 1) * tensor.element_size(), name))
        device, end, owner = None, None, None
        for place, start, stop, name in sorted(spans):  # device by device, in memory order
            if place == device and start < end:  # starts before the last span ended: they overlap
                return owner, name
            if place != device or stop > end:
                device, end, owner = place, stop, name
        return None
