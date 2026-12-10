package smalljson.math.numbers;

import java.math.BigInteger;

/**
 * Whole numbers stored without a sign (U64 in a weight file). Java's long always has a sign, so the upper half of
 * those numbers would read as negative.
 */
public final class Unsigned {
    private Unsigned() {
    }

    /** The 64 bits of {@code bits} read as a number from 0 to 2^64 - 1. */
    public static BigInteger toBigInteger(long bits) {
        BigInteger value = BigInteger.valueOf(bits & Long.MAX_VALUE);
        return bits < 0 ? value.setBit(63) : value;
    }
}
