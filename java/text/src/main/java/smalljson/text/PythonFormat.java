package smalljson.text;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.Locale;

/**
 * Python's number formats, character for character: {@code f"{x:.1f}"}, {@code f"{x:.0%}"}, {@code f"{n:,}"} and
 * {@code f"{x:g}"}. Python rounds the exact binary value of a float to the nearest, and a tie to the even digit;
 * Java's String.format rounds a tie up. The README results table must come out the same from both versions.
 */
public final class PythonFormat {
    private PythonFormat() {
    }

    /** {@code f"{value:.Nf}"}. */
    public static String fixed(double value, int digits) {
        if (!Double.isFinite(value)) {
            return Double.isNaN(value) ? "nan" : value > 0 ? "inf" : "-inf";
        }
        String text = new BigDecimal(value).setScale(digits, RoundingMode.HALF_EVEN).toPlainString();
        return (value < 0 || (value == 0 && 1 / value < 0)) && !text.startsWith("-") ? "-" + text : text;
    }

    /** {@code f"{value:.N%}"}: the value times 100 (in floating point, as Python does it), then a percent sign. */
    public static String percent(double value, int digits) {
        return fixed(value * 100, digits) + "%";
    }

    /** {@code f"{count:,}"}: a whole number with a comma between each group of three digits. */
    public static String thousands(long count) {
        return String.format(Locale.ROOT, "%,d", count);
    }

    /**
     * {@code f"{value:g}"}: 6 significant digits, no trailing zeros, and the e notation for numbers below 0.0001 or
     * from 1,000,000 up ("1e-05", "1.5e+06").
     */
    public static String g(double value) {
        if (!Double.isFinite(value)) {
            return Double.isNaN(value) ? "nan" : value > 0 ? "inf" : "-inf";
        }
        if (value == 0) {
            return 1 / value < 0 ? "-0" : "0";
        }
        BigDecimal rounded = new BigDecimal(value).round(new MathContext(6, RoundingMode.HALF_EVEN));
        int exponent = rounded.precision() - rounded.scale() - 1;  // the power of ten of the first digit
        if (exponent < -4 || exponent >= 6) {
            BigDecimal mantissa = rounded.movePointLeft(exponent).stripTrailingZeros();
            String digits = Integer.toString(Math.abs(exponent));
            return mantissa.toPlainString() + "e" + (exponent < 0 ? "-" : "+") + (digits.length() < 2 ? "0" : "")
                + digits;
        }
        String plain = rounded.stripTrailingZeros().toPlainString();
        return plain;
    }
}
