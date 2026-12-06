package smalljson.util;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;

/**
 * Python's {@code repr()} of a float, character for character: the shortest decimal that reads back as exactly the
 * same number ({@code 0.1}, {@code 1e-05}, {@code 1e+16}, {@code 123.0}).
 *
 * <p>Java's own {@code Double.toString} writes {@code 1.0E-5} and, in Java 17, sometimes more digits than needed. The
 * JSON files must look exactly like Python's, so this class finds the digits itself: for 1, 2, 3, ... digits it
 * tries the decimals next to the number and keeps the first that reads back exactly.
 */
public final class PythonFloat {
    private PythonFloat() {
    }

    /** The text Python's {@code repr(value)} gives. NaN and the infinities are written as JSON writes them. */
    public static String repr(double value) {
        if (Double.isNaN(value)) {
            return "NaN";
        }
        if (Double.isInfinite(value)) {
            return value > 0 ? "Infinity" : "-Infinity";
        }
        String sign = (Double.doubleToRawLongBits(value) < 0) ? "-" : "";  // keeps -0.0
        double size = Math.abs(value);
        if (size == 0.0) {
            return sign + "0.0";
        }
        BigDecimal shortest = shortestDecimal(size);
        String digits = shortest.unscaledValue().toString();
        int decimalPoint = digits.length() - shortest.scale();  // value = 0.digits x 10^decimalPoint
        return sign + layOut(digits, decimalPoint);
    }

    /** The decimal with the fewest digits that reads back as {@code size}; of those, the one closest to it. */
    private static BigDecimal shortestDecimal(double size) {
        BigDecimal exact = new BigDecimal(size);
        for (int digits = 1; digits <= 17; digits++) {
            BigDecimal best = null;
            for (RoundingMode mode : new RoundingMode[] {RoundingMode.HALF_EVEN, RoundingMode.FLOOR,
                                                         RoundingMode.CEILING}) {
                BigDecimal candidate = exact.round(new MathContext(digits, mode));
                if (candidate.doubleValue() == size && (best == null
                        || candidate.subtract(exact).abs().compareTo(best.subtract(exact).abs()) < 0)) {
                    best = candidate;
                }
            }
            if (best != null) {
                return best.stripTrailingZeros();
            }
        }
        return exact.round(new MathContext(17, RoundingMode.HALF_EVEN)).stripTrailingZeros();
    }

    /** Python's layout: plain digits from 0.0001 up to 10^16, otherwise the e notation with two exponent digits. */
    private static String layOut(String digits, int decimalPoint) {
        if (decimalPoint <= -4 || decimalPoint > 16) {
            int exponent = decimalPoint - 1;
            String mantissa = digits.length() == 1 ? digits : digits.charAt(0) + "." + digits.substring(1);
            String size = Integer.toString(Math.abs(exponent));
            return mantissa + "e" + (exponent < 0 ? "-" : "+") + (size.length() < 2 ? "0" + size : size);
        }
        if (decimalPoint <= 0) {
            return "0." + "0".repeat(-decimalPoint) + digits;
        }
        if (decimalPoint >= digits.length()) {
            return digits + "0".repeat(decimalPoint - digits.length()) + ".0";
        }
        return digits.substring(0, decimalPoint) + "." + digits.substring(decimalPoint);
    }
}
