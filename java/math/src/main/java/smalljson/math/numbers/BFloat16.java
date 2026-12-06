package smalljson.math.numbers;

/**
 * bfloat16 ("brain float"): 16-bit numbers that keep the range of 32-bit numbers but fewer digits. The release
 * models are stored in it, which halves the download.
 *
 * <p>A bfloat16 number is exactly the first 16 bits of a 32-bit float (sign, exponent, the first 7 bits of the
 * fraction). So going to 32 bits only adds 16 zero bits; going to 16 bits rounds away the last 16 bits.
 */
public final class BFloat16 {
    /** The bfloat16 PyTorch writes for any NaN ("not a number"). */
    public static final int NOT_A_NUMBER = 0x7FC0;

    private BFloat16() {
    }

    /** The 32-bit float of bfloat16 bits. Exact: no number changes. */
    public static float toFloat(int bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }

    /**
     * The bfloat16 bits of a 32-bit float, rounded to the nearest, and on a tie to the one whose last bit is 0
     * ("round half to even"), as PyTorch does. Adding 0x7FFF (plus 1 if the bit that stays last is 1) before
     * cutting off the last 16 bits does exactly that: below half nothing carries, above half it always carries,
     * and exactly half carries only when the last kept bit adds its 1. NaN needs its own line: a NaN such as
     * 0x7F800001 would otherwise round to 0x7F80, infinity.
     */
    public static int fromFloat(float value) {
        if (Float.isNaN(value)) {
            return NOT_A_NUMBER;
        }
        long bits = Float.floatToRawIntBits(value) & 0xFFFFFFFFL;  // 64 bits, so that adding cannot overflow
        long lastKept = (bits >>> 16) & 1;
        return (int) (((bits + 0x7FFF + lastKept) >>> 16) & 0xFFFF);
    }
}
