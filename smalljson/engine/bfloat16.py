"""bfloat16 ("brain float"): 16-bit numbers that keep the range of 32-bit numbers but fewer digits. The release
models are stored in it, which halves the download. NumPy has no bfloat16 type, but none is needed:

    a bfloat16 number is exactly the first 16 bits of a 32-bit float (sign, exponent, the first 7 bits of the
    fraction). So going to 32 bits only adds 16 zero bits; going to 16 bits rounds away the last 16 bits.
"""
import numpy as np

NOT_A_NUMBER = 0x7FC0  # the bfloat16 PyTorch writes for any NaN ("not a number")


def from_bfloat16(bits):
    """32-bit floats from bfloat16 bits (a NumPy array of uint16). Exact: no number changes."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def to_bfloat16(numbers):
    """bfloat16 bits (uint16) for 32-bit floats, rounded to the nearest, and on a tie to the one whose last bit
    is 0 ("round half to even"), as PyTorch does. Rounding happens by adding 0x7FFF (plus 1 if the bit that stays
    last is 1) before cutting off the last 16 bits."""
    numbers = np.ascontiguousarray(numbers, dtype=np.float32)
    bits = numbers.view(np.uint32).astype(np.uint64)  # 64 bits, so that adding cannot overflow
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    rounded[np.isnan(numbers)] = NOT_A_NUMBER
    return rounded
