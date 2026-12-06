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
        """The 8-byte length, then the JSON header; both checked against the file's real size."""
        file_size = self.path.stat().st_size
        start = stream.read(8)
        size = struct.unpack("<Q", start)[0] if len(start) == 8 else None
        raw = stream.read(size) if size is not None and size <= file_size - 8 else b""
        if size is None or len(raw) != size:
            raise ValueError(f"{self.path}: not a complete safetensors file")
        return json.loads(raw)

    def read(self):
        """Every tensor of the file. They share one block of memory with the whole file, so keeping any one of them
        keeps the whole file in memory (models copy the numbers into their own weights, which is fine)."""
        with open(self.path, "rb") as stream:
            header = self.read_header(stream)
            data = bytearray(self.path.stat().st_size - stream.tell())
            if stream.readinto(data) != len(data):
                raise ValueError(f"{self.path}: the file is shorter than expected")
        tensors, spans = {}, []
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype, (begin, end) = DTYPES[info["dtype"]], info["data_offsets"]
            item = torch.empty((), dtype=dtype).element_size()
            if min(info["shape"], default=0) < 0 or not 0 <= begin <= end <= len(data) or \
                    end - begin != math.prod(info["shape"]) * item:
                raise ValueError(f"{self.path}: tensor {name} does not fit its place in the file")
            spans.append((begin, end))
            count = (end - begin) // item
            if count == 0:
                tensors[name] = torch.empty(info["shape"], dtype=dtype)
            else:  # a view into `data`, not a copy: writing to the tensor would change `data`
                tensors[name] = torch.frombuffer(data, dtype=dtype, count=count, offset=begin).reshape(info["shape"])
        edges = [edge for span in sorted(spans) for edge in span]
        if edges and (edges[0] != 0 or edges[-1] != len(data) or edges[1:-1:2] != edges[2::2]):
            raise ValueError(f"{self.path}: the tensors overlap, leave gaps, or do not fill the file")
        return tensors

    def write(self, tensors, metadata=None):
        """Bigger number types first, so every tensor starts at a multiple of its own size (aligned reads)."""
        items = sorted(tensors.items(), key=lambda item: (-item[1].element_size(), item[0]))
        header, offset = {"__metadata__": metadata or {"format": "pt"}}, 0
        for name, tensor in items:
            size = tensor.numel() * tensor.element_size()
            header[name] = {"dtype": NAMES[tensor.dtype], "shape": list(tensor.shape),
                            "data_offsets": [offset, offset + size]}
            offset += size
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)  # pad the header, so the data starts at a multiple of 8
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as stream:
            stream.write(struct.pack("<Q", len(text)) + text)
            for _, tensor in items:
                # contiguous(): a slice or a transposed tensor can be spread out in memory; this makes one block
                tensor = tensor.detach().cpu().contiguous()
                # The tensor's raw bytes, read straight from its memory. (Without NumPy, which this project does
                # not use and which has no bfloat16 type anyway.)
                stream.write(ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size()))
