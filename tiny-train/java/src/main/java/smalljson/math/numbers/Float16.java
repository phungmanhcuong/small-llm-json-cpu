package smalljson.math.numbers;

/** 16-bit IEEE floats ("half precision", F16 in a weight file), turned into 32-bit floats. */
public final class Float16 {
    private Float16() {
    }

    /** A 16-bit IEEE float (its 16 bits, 0 to 65535) as a 32-bit float. Exact: every 16-bit float is a 32-bit one. */
    public static float toFloat(int half) {
        int sign = half >>> 15;
        int exponent = (half >>> 10) & 0x1F;
        int fraction = half & 0x3FF;
        if (exponent == 31) {  // infinity or NaN: keep the fraction bits, as NumPy does
            return Float.intBitsToFloat((sign << 31) | 0x7F800000 | (fraction << 13));
        }
        if (exponent == 0) {  // zero or a number too small for the normal form: fraction x 2^-24
            float value = fraction * 0x1p-24f;
            return sign == 1 ? -value : value;
        }
        return Float.intBitsToFloat((sign << 31) | ((exponent + 112) << 23) | (fraction << 13));
    }
}
