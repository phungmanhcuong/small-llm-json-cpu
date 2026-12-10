package smalljson.math.random;

import java.util.SplittableRandom;

/**
 * Random 32-bit numbers from Java's own generator (SplittableRandom). A seed makes them repeatable: the same seed
 * gives the same numbers every time. These are not Python's numbers; {@link PythonRandom} gives those.
 */
public final class SeededRandom {
    private final SplittableRandom generator;

    public SeededRandom(long seed) {
        generator = new SplittableRandom(seed);
    }

    /** {@code count} random numbers, spread evenly between low and high. */
    public float[] uniform(int count, double low, double high) {
        float[] numbers = new float[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = (float) (low + (high - low) * generator.nextDouble());
        }
        return numbers;
    }

    /** {@code count} random numbers from the bell curve with this mean and spread (standard deviation). */
    public float[] normal(int count, double mean, double spread) {
        float[] numbers = new float[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = (float) (mean + spread * generator.nextGaussian());
        }
        return numbers;
    }
}
