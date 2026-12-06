package smalljson.engine;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

import smalljson.util.Threads;

/** The matrix multiply: right, the same with any number of threads, and the two ways of working it out agree. */
class MatMulTest {
    /** Shapes with edges: rows not a multiple of 4, columns not a multiple of 16, a shared length above 256. */
    private static final int[][] SHAPES = {{1, 1, 1}, {3, 5, 7}, {13, 300, 37}, {64, 576, 192}, {6, 1000, 17}};

    private static float[] numbers(int count, long seed) {
        Random random = new Random(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            values[i] = (float) random.nextGaussian();
        }
        return values;
    }

    /** The product worked out slowly, in 64-bit numbers. */
    private static double[] exact(float[] a, float[] b, int m, int k, int n) {
        double[] c = new double[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                for (int kk = 0; kk < k; kk++) {
                    c[i * n + j] += (double) a[i * k + kk] * b[kk * n + j];
                }
            }
        }
        return c;
    }

    @Test
    void theProductIsRightAndTheSameForAnyNumberOfThreads() {
        int before = Threads.count();
        try {
            for (int[] s : SHAPES) {
                float[] a = numbers(s[0] * s[1], 1);
                float[] b = numbers(s[1] * s[2], 2);
                double[] want = exact(a, b, s[0], s[1], s[2]);
                Threads.use(1);
                float[] one = MatMul.multiply(a, b, s[0], s[1], s[2]);
                Threads.use(4);
                float[] four = MatMul.multiply(a, b, s[0], s[1], s[2]);
                assertArrayEquals(one, four, 0f, "the thread count changed the result");  // exactly
                assertArrayEquals(one, MatMul.multiplyHere(a, b, s[0], s[1], s[2]), 0f);
                for (int i = 0; i < want.length; i++) {
                    assertEquals(want[i], one[i], 1e-4 * Math.sqrt(s[1]) * (1 + Math.abs(want[i])));
                }
            }
        } finally {
            Threads.use(before);
        }
    }

    @Test
    void thePlainLoopsAndTheVectorLoopsAgree() {
        for (int[] s : SHAPES) {
            float[] a = numbers(s[0] * s[1], 3);
            float[] b = numbers(s[1] * s[2], 4);
            float[] plain = MatMul.plainMultiply(a, b, s[0], s[1], s[2]);
            float[] used = MatMul.multiply(a, b, s[0], s[1], s[2]);  // the vector loops when Java has the module
            for (int i = 0; i < plain.length; i++) {
                assertTrue(Math.abs(plain[i] - used[i]) <= 1e-5 * Math.sqrt(s[1]) * (1 + Math.abs(plain[i])),
                           "plain " + plain[i] + ", used " + used[i]);
            }
        }
    }

    @Test
    void transposeTurnsRowsIntoColumns() {
        float[] a = numbers(37 * 70, 5);
        float[] t = MatMul.transpose(a, 37, 70);
        for (int r = 0; r < 37; r++) {
            for (int c = 0; c < 70; c++) {
                assertEquals(a[r * 70 + c], t[c * 37 + r]);
            }
        }
    }
}
