package smalljson.math.random;

import java.math.BigInteger;
import java.util.List;

/**
 * The random numbers of Python's {@code random.Random(seed)}, number for number.
 *
 * <p>The practice data is made by drawing from Python's generator, and the training batches are shuffled by it.
 * To make exactly the same data files and the same batches, the Java version copies that generator: the Mersenne
 * Twister (MT19937), seeded the way Python seeds it from a whole number, and the three calls the code uses:
 * {@link #random()}, {@link #choice(List)} and {@link #shuffle(List)}. The steps follow CPython's
 * {@code _randommodule.c} and {@code random.py}.
 */
public final class PythonRandom {
    private static final int N = 624;
    private static final int M = 397;
    private static final int MATRIX_A = 0x9908b0df;
    private static final int UPPER_MASK = 0x80000000;
    private static final int LOWER_MASK = 0x7fffffff;

    private final int[] state = new int[N];
    private int index;

    /** The same numbers as Python's {@code random.Random(seed)}. */
    public PythonRandom(long seed) {
        this(BigInteger.valueOf(seed));
    }

    /** The same numbers as Python's {@code random.Random(seed)}, for any whole number. */
    public PythonRandom(BigInteger seed) {
        // Python takes the absolute value and cuts it into 32-bit words, the lowest word first (at least one word).
        BigInteger value = seed.abs();
        int words = Math.max(1, (value.bitLength() + 31) / 32);
        int[] key = new int[words];
        for (int i = 0; i < words; i++) {
            key[i] = value.shiftRight(32 * i).intValue();  // the lowest 32 bits of what is left
        }
        seedWithArray(key);
    }

    private void seedWithNumber(int seed) {
        state[0] = seed;
        for (int i = 1; i < N; i++) {
            state[i] = 1812433253 * (state[i - 1] ^ (state[i - 1] >>> 30)) + i;
        }
        index = N;
    }

    private void seedWithArray(int[] key) {
        seedWithNumber(19650218);
        int i = 1;
        int j = 0;
        for (int k = Math.max(N, key.length); k > 0; k--) {
            state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >>> 30)) * 1664525)) + key[j] + j;
            i++;
            j++;
            if (i >= N) {
                state[0] = state[N - 1];
                i = 1;
            }
            if (j >= key.length) {
                j = 0;
            }
        }
        for (int k = N - 1; k > 0; k--) {
            state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >>> 30)) * 1566083941)) - i;
            i++;
            if (i >= N) {
                state[0] = state[N - 1];
                i = 1;
            }
        }
        state[0] = 0x80000000;  // makes sure the state is not all zeros
    }

    /** The next 32 random bits, as a number from 0 to 2^32 - 1. */
    public long nextBits32() {
        if (index >= N) {  // make the next 624 numbers at once
            for (int k = 0; k < N; k++) {
                int y = (state[k] & UPPER_MASK) | (state[(k + 1) % N] & LOWER_MASK);
                state[k] = state[(k + M) % N] ^ (y >>> 1) ^ ((y & 1) != 0 ? MATRIX_A : 0);
            }
            index = 0;
        }
        int y = state[index++];
        y ^= y >>> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >>> 18;
        return y & 0xffffffffL;
    }

    /** Python's {@code random()}: a number from 0 (included) to 1 (not included), with 53 random bits. */
    public double random() {
        long a = nextBits32() >>> 5;  // 27 bits
        long b = nextBits32() >>> 6;  // 26 bits
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    /** Python's {@code getrandbits(k)}, for k from 1 to 32. */
    long randomBits(int k) {
        return nextBits32() >>> (32 - k);
    }

    /**
     * Python's {@code _randbelow(n)}: a whole number from 0 to n - 1. It draws as many bits as n has and tries again
     * while the number is too big, so every number is equally likely.
     */
    public int below(int n) {
        int k = 32 - Integer.numberOfLeadingZeros(n);  // n.bit_length()
        long r = randomBits(k);
        while (r >= n) {
            r = randomBits(k);
        }
        return (int) r;
    }

    /** Python's {@code choice(seq)}: one item, each equally likely. */
    public <T> T choice(List<T> items) {
        return items.get(below(items.size()));
    }

    /** Python's {@code shuffle(x)}: a new order, made in place, from the last item to the second. */
    public <T> void shuffle(List<T> items) {
        for (int i = items.size() - 1; i > 0; i--) {
            int j = below(i + 1);
            T kept = items.get(i);
            items.set(i, items.get(j));
            items.set(j, kept);
        }
    }
}
