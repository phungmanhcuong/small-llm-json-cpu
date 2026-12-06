package smalljson.engine;

import java.util.SplittableRandom;

/**
 * Random starting weights, from one random number generator that a seed can reset (Python: engine/init.py).
 *
 * <p>The same seed gives the same "random" weights every time, so a run can be repeated exactly. The numbers differ
 * from the Python version's for the same seed: it uses NumPy's generator, this uses Java's (just as NumPy's numbers
 * differ from PyTorch's). In this project only the MoE router starts random; everything else is loaded from the
 * pretrained model.
 */
public final class Init {
    private static SplittableRandom generator = new SplittableRandom(0);
    private static boolean skipping;

    private Init() {
    }

    /** Restart the random numbers from {@code seed}. */
    public static synchronized void seed(long seed) {
        generator = new SplittableRandom(seed);
    }

    /**
     * Inside {@code try (var off = Init.noRandomWeights()) {...}}, new weight tables start at 0 instead of random.
     * Loading a model uses it: its weights are about to be read from a file, so drawing 135 million random numbers
     * first would only waste time.
     */
    public static final class NoRandomWeights implements AutoCloseable {
        private final boolean before = skipping;

        private NoRandomWeights() {
            skipping = true;
        }

        @Override
        public void close() {
            skipping = before;
        }
    }

    public static NoRandomWeights noRandomWeights() {
        return new NoRandomWeights();
    }

    /** {@code count} random 32-bit numbers, spread evenly between low and high. */
    public static synchronized float[] uniform(int count, double low, double high) {
        float[] numbers = new float[count];
        if (!skipping) {
            for (int i = 0; i < count; i++) {
                numbers[i] = (float) (low + (high - low) * generator.nextDouble());
            }
        }
        return numbers;
    }

    /** {@code count} random 32-bit numbers from the bell curve with this mean and spread (standard deviation). */
    public static synchronized float[] normal(int count, double mean, double spread) {
        float[] numbers = new float[count];
        if (!skipping) {
            for (int i = 0; i < count; i++) {
                numbers[i] = (float) (mean + spread * generator.nextGaussian());
            }
        }
        return numbers;
    }
}
