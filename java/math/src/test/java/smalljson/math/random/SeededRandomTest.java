package smalljson.math.random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

import java.util.Arrays;
import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

/** Java's seeded random numbers, used for random starting weights (only the MoE router has them). */
class SeededRandomTest {
    @Test
    void theSameSeedGivesTheSameNumbersAndAnotherSeedOthers() {
        assertArrayEquals(new SeededRandom(5).normal(6, 0, 0.02), new SeededRandom(5).normal(6, 0, 0.02));
        assertFalse(Arrays.equals(new SeededRandom(5).normal(6, 0, 0.02), new SeededRandom(6).normal(6, 0, 0.02)));
    }

    @Test
    void theNumbersAreJavasSplittableRandomSoARunStartsAsBefore() {
        SplittableRandom java = new SplittableRandom(7);
        SeededRandom random = new SeededRandom(7);
        float[] uniform = random.uniform(3, -0.5, 0.5);
        float[] normal = random.normal(3, 1, 0.02);
        for (int i = 0; i < 3; i++) {
            assertEquals((float) (-0.5 + 1.0 * java.nextDouble()), uniform[i]);
        }
        for (int i = 0; i < 3; i++) {
            assertEquals((float) (1 + 0.02 * java.nextGaussian()), normal[i]);
        }
    }
}
