"""Record weight files written by the Python version, so the Java version can be checked against them.

    python tests/fixtures/recorders/record_java_weights.py     (from the repo root)

Writes into tests/fixtures/java/:
    all_types.safetensors        one tensor of every number type the format has, with a shape-() and an empty one
    all_types_bf16.safetensors   the same tensors written with bfloat16=True (floats stored in 16 bits)
    all_types.json               for each tensor: its type, shape, values, and the values as 32-bit floats
The Java version must read both files, and must write the same tensors into byte-for-byte the same files.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from smalljson.support.weights import SafetensorsFile  # after the line above: needs the repo root on the path

METADATA = {"format": "pt", "note": "caf" + chr(0xE9)}  # a non-ASCII note: written as é in the header


def tensors():
    numbers = np.random.default_rng(3)
    return {
        "f64": np.array([0.1, -2.5, 1e300, 5e-324, 1 / 3], dtype=np.float64),
        "f32": numbers.standard_normal((3, 5)).astype(np.float32),
        "f16": np.array([[0.5, -1.25], [65504, 6e-8]], dtype=np.float16),  # the largest half and a tiny one
        "i64": np.array([-(2 ** 63), 2 ** 63 - 1, 0, -1, 2 ** 53 + 1], dtype=np.int64),
        "i32": np.array([-(2 ** 31), 2 ** 31 - 1, 7], dtype=np.int32),
        "i16": np.array([-(2 ** 15), 2 ** 15 - 1], dtype=np.int16),
        "i8": np.array([-128, 127, 0], dtype=np.int8),
        "u64": np.array([0, 2 ** 64 - 1, 2 ** 63, 2 ** 24 + 1], dtype=np.uint64),
        "u32": np.array([0, 2 ** 32 - 1, 16777217], dtype=np.uint32),
        "u16": np.array([0, 65535], dtype=np.uint16),
        "u8": np.array([0, 255, 9], dtype=np.uint8),
        "flag": np.array([True, False, True]),
        "gate": np.array(0.5, dtype=np.float32),  # a single number: shape ()
        "empty": np.zeros((0, 3), dtype=np.float32),
        "many": (numbers.standard_normal((4, 7, 3)) * 10.0 ** numbers.integers(-6, 6, (4, 7, 3))).astype(np.float32),
    }


def main():
    out = ROOT / "tests" / "fixtures" / "java"
    values = tensors()
    SafetensorsFile(out / "all_types.safetensors").write(values, metadata=METADATA)
    SafetensorsFile(out / "all_types_bf16.safetensors").write(values, metadata=METADATA, bfloat16=True)
    record = {name: {"dtype": SafetensorsFile(out / "all_types.safetensors").header()[name]["dtype"],
                     "shape": list(array.shape), "values": array.reshape(-1).tolist(),
                     "as_float32": [float(v) for v in np.asarray(array, dtype=np.float32).reshape(-1)]}
              for name, array in values.items()}
    (out / "all_types.json").write_text(json.dumps({"metadata": METADATA, "tensors": record}, indent=1) + "\n",
                                        encoding="utf-8")
    print(f"wrote {out}/all_types*: {len(values)} tensors")


if __name__ == "__main__":
    main()
