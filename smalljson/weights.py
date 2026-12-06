"""Reading and writing .safetensors weight files with plain Python and PyTorch (no safetensors package).

The format is simple:
    8 bytes      the length of the header (a little-endian unsigned number)
    header       JSON: for every tensor its number type, shape, and where its bytes are
    data         all the tensors' bytes, one after another, with no gaps
"""
import ctypes
import json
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
            size = struct.unpack("<Q", stream.read(8))[0]
            return json.loads(stream.read(size))

    def read(self):
        with open(self.path, "rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
            data = bytearray(self.path.stat().st_size - 8 - size)
            stream.readinto(data)  # one copy of the whole file in memory; the tensors below are views into it
        tensors = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype, (begin, end) = DTYPES[info["dtype"]], info["data_offsets"]
            count = (end - begin) // torch.empty((), dtype=dtype).element_size()
            if count == 0:
                tensors[name] = torch.empty(info["shape"], dtype=dtype)
            else:
                tensors[name] = torch.frombuffer(data, dtype=dtype, count=count, offset=begin).reshape(info["shape"])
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
                tensor = tensor.detach().cpu().contiguous()
                stream.write(ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size()))
