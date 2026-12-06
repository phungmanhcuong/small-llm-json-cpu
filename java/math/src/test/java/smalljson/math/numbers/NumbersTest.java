package smalljson.math.numbers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigInteger;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/**
 * Number types and rounding: 16-bit "brain floats" (bfloat16, checked against PyTorch's own rounding), 16-bit IEEE
 * floats, unsigned 64-bit whole numbers, and Python's round.
 */
class NumbersTest {
    /** 16-bit float bits, and the 32-bit float bits that NumPy gives for them (astype(np.float32), NumPy 2.5.5). */
    private static final int[][] FLOAT16 = {
        {0x0000, 0x00000000}, {0x8000, 0x80000000},  // zero and minus zero
        {0x0001, 0x33800000}, {0x8001, 0xB3800000},  // the smallest numbers (2^-24)
        {0x03FF, 0x387FC000}, {0x0400, 0x38800000},  // the last tiny number, the first normal one
        {0x3C00, 0x3F800000}, {0x3555, 0x3EAAA000}, {0xC000, 0xC0000000}, {0x7BFF, 0x477FE000},  // 1, 1/3, -2, 65504
        {0x7C00, 0x7F800000}, {0xFC00, 0xFF800000},  // infinity, minus infinity
        {0x7E00, 0x7FC00000}, {0xFE00, 0xFFC00000}, {0x7E01, 0x7FC02000},  // NaN keeps its sign and its extra bits
    };

    @Test
    @SuppressWarnings("unchecked")
    void bfloat16RoundsExactlyLikePytorch() {
        Map<String, Object> reference = (Map<String, Object>) Repo.json("tests/fixtures/torch_reference/reference.json");
        Map<String, Object> cases = (Map<String, Object>) reference.get("bfloat16");
        List<Object> floats = (List<Object>) cases.get("float32_bits");
        List<Object> expected = (List<Object>) cases.get("bfloat16_bits");
        assertTrue(floats.size() > 100);
        for (int i = 0; i < floats.size(); i++) {
            float value = Float.intBitsToFloat((int) (long) (Long) floats.get(i));
            int bits = BFloat16.fromFloat(value);
            assertEquals(expected.get(i), (long) bits, "float bits " + floats.get(i));
            assertEquals(bits, BFloat16.fromFloat(BFloat16.toFloat(bits)));  // a bfloat16 number survives the trip
        }
    }

    @Test
    void float16GivesNumpysBitsForZerosTinyNumbersInfinityAndNan() {
        for (int[] pair : FLOAT16) {
            assertEquals(pair[1], Float.floatToRawIntBits(Float16.toFloat(pair[0])),
                         "float16 bits " + Integer.toHexString(pair[0]));
        }
    }

    @Test
    void unsignedReadsTheTopBitAsTwoToThe63() {
        assertEquals(new BigInteger("5"), Unsigned.toBigInteger(5));
        assertEquals(new BigInteger("18446744073709551615"), Unsigned.toBigInteger(-1));  // all 64 bits on
        assertEquals(new BigInteger("9223372036854775808"), Unsigned.toBigInteger(Long.MIN_VALUE));  // only the top
        assertEquals(new BigInteger("9223372036854775809"), Unsigned.toBigInteger(Long.MIN_VALUE + 1));
    }

    @Test
    void roundingGivesPythonsRoundAndATieGoesToTheEvenDigit() {  // each expected number is what Python's round gave
        assertEquals(0.12, Rounding.round(0.125, 2));  // 0.125 is exactly halfway: the even digit wins
        assertEquals(0.38, Rounding.round(0.375, 2));
        assertEquals(2.0, Rounding.round(2.5, 0));
        assertEquals(4.0, Rounding.round(3.5, 0));
        assertEquals(-0.12, Rounding.round(-0.125, 2));
        assertEquals(2.67, Rounding.round(2.675, 2));  // 2.675 is stored as 2.67499999..., just below halfway
        assertEquals(1.0, Rounding.round(1.0005, 3));  // the same: just below halfway
        assertEquals(0.3, Rounding.round(0.1 + 0.2, 4));
        assertEquals(1.2346, Rounding.round(1.23456789, 4));
        assertEquals(123.5, Rounding.round(123.456, 1));
        assertEquals(Double.POSITIVE_INFINITY, Rounding.round(Double.POSITIVE_INFINITY, 2));
        assertEquals(Double.NEGATIVE_INFINITY, Rounding.round(Double.NEGATIVE_INFINITY, 2));
        assertTrue(Double.isNaN(Rounding.round(Double.NaN, 2)));
    }
}
