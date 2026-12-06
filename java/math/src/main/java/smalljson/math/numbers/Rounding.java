package smalljson.math.numbers;

import java.math.BigDecimal;
import java.math.RoundingMode;

/** Rounding numbers the way Python does. */
public final class Rounding {
    private Rounding() {
    }

    /**
     * Python's round(value, digits): the nearest decimal with that many digits (a tie goes to the even one). One
     * difference: a negative number that rounds to zero gives 0.0 here and -0.0 in Python. This project rounds only
     * numbers that cannot be negative (losses, seconds, shares of the learning rate).
     */
    public static double round(double value, int digits) {
        if (!Double.isFinite(value)) {
            return value;
        }
        return new BigDecimal(value).setScale(digits, RoundingMode.HALF_EVEN).doubleValue();
    }
}
