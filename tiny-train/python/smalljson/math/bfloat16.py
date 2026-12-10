"""bfloat16 ("brain float"): 16-bit numbers that keep the range of 32-bit numbers but fewer digits. The release
models are stored in it, which halves the download. NumPy has no bfloat16 type, but none is needed:

    a bfloat16 number is exactly the first 16 bits of a 32-bit float (sign, exponent, the first 7 bits of the
    fraction). So going to 32 bits only adds 16 zero bits; going to 16 bits rounds away the last 16 bits.
"""
import numpy as np

NOT_A_NUMBER = 0x7FC0  # the bfloat16 PyTorch writes for any NaN ("not a number")


def from_bfloat16(bits):
    """32-bit floats from bfloat16 bits (a NumPy array of uint16). Exact: no number changes."""
    wide = np.asarray(bits, dtype=np.uint16).astype(np.uint32)
    return np.asarray(wide << np.uint32(16)).view(np.float32)


def to_bfloat16(numbers):
    """bfloat16 bits (uint16) for 32-bit floats, rounded to the nearest, and on a tie to the one whose last bit
    is 0 ("round half to even"), as PyTorch does. Rounding happens by adding 0x7FFF (plus 1 if the bit that stays
    last is 1) before cutting off the last 16 bits.

    A 32-bit float is [1 sign bit | 8 exponent bits | 7 bits that stay | 16 bits cut off]. Why adding 0x7FFF works:
    if the 16 cut-off bits are below 0x8000 (less than half), nothing carries into the bits that stay: rounded
    down. Above 0x8000 (more than half), it always carries: rounded up. Exactly 0x8000 (a tie) carries only when
    the last bit that stays adds its 1: rounded to the even one. A tie, in hexadecimal: 0x3F80_8000 is exactly halfway between 0x3F80 and 0x3F81. The bit that stays last is 0,
    so nothing is added to carry: it rounds to 0x3F80, the even one. 0x3F81_8000 has a last kept bit of 1, so it
    rounds up, to 0x3F82. NaN needs its own line: a NaN such as 0x7F80_0001 would round to 0x7F80, infinity.

    The constants are NumPy uint64 numbers, not plain Python ones: NumPy 1 turns a single uint64 number plus a
    Python number into a float, and then the bit shifts fail."""
    numbers = np.asarray(numbers, dtype=np.float32, order="C")  # one block of memory; a single number stays one
    bits = numbers.view(np.uint32).astype(np.uint64)  # 64 bits, so that adding cannot overflow
    sixteen, one, rounding = np.uint64(16), np.uint64(1), np.uint64(0x7FFF)
    last_kept = (bits >> sixteen) & one  # the last bit that stays
    rounded = np.asarray((bits + rounding + last_kept) >> sixteen, dtype=np.uint16)  # an array, even of 1 number
    rounded[np.isnan(numbers)] = NOT_A_NUMBER
    return rounded
