package smalljson;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

/**
 * Numbers that the Python version recorded (in tests/fixtures) as Java arrays, and a check that two lists of 32-bit
 * numbers agree up to their last few bits. Shared by the tests of all three modules, like {@link Repo}.
 */
public final class Recorded {
    private static final double RELATIVE = 2e-5;
    private static final double ABSOLUTE = 2e-6;

    private Recorded() {
    }

    public static float[] floats(Object values) {
        List<?> list = (List<?>) values;
        float[] floats = new float[list.size()];
        for (int i = 0; i < floats.length; i++) {
            floats[i] = ((Number) list.get(i)).floatValue();
        }
        return floats;
    }

    public static int[] ints(Object values) {
        return ((List<?>) values).stream().mapToInt(v -> ((Number) v).intValue()).toArray();
    }

    /** Close enough: the same numbers up to the last few bits (different adding orders). */
    public static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": count");
        for (int i = 0; i < expected.length; i++) {
            double allowed = ABSOLUTE + RELATIVE * Math.abs(expected[i]);
            assertTrue(Math.abs(expected[i] - actual[i]) <= allowed,
                       what + "[" + i + "]: Python " + expected[i] + ", Java " + actual[i]);
        }
    }
}
