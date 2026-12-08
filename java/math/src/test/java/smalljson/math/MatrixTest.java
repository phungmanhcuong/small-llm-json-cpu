package smalljson.math;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

/** Matrix: its operations, and the product: right, the same with any number of threads, and the two ways of working it out agree. */
class MatrixTest {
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
                Matrix a = new Matrix(numbers(s[0] * s[1], 1), s[0], s[1]);
                Matrix b = new Matrix(numbers(s[1] * s[2], 2), s[1], s[2]);
                double[] want = exact(a.data(), b.data(), s[0], s[1], s[2]);
                Threads.use(1);
                Matrix one = a.times(b);
                Threads.use(4);
                Matrix four = a.times(b);
                assertEquals(one, four, "the thread count changed the result");  // exactly
                assertEquals(one, a.timesHere(b));
                assertEquals(s[0], one.rows());
                assertEquals(s[2], one.columns());
                for (int i = 0; i < want.length; i++) {
                    assertEquals(want[i], one.data()[i], 1e-4 * Math.sqrt(s[1]) * (1 + Math.abs(want[i])));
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
            float[] plain = new MatMul().multiply(a, b, s[0], s[1], s[2], true);
            assertArrayEquals(plain, new MatMul().multiply(a, b, s[0], s[1], s[2], false), 0f);
            // the vector loops when Java has the module
            float[] used = new Matrix(a, s[0], s[1]).times(new Matrix(b, s[1], s[2])).data();
            for (int i = 0; i < plain.length; i++) {
                assertTrue(Math.abs(plain[i] - used[i]) <= 1e-5 * Math.sqrt(s[1]) * (1 + Math.abs(plain[i])),
                           "plain " + plain[i] + ", used " + used[i]);
            }
        }
    }

    @Test
    void transposeTurnsRowsIntoColumns() {
        Matrix a = new Matrix(numbers(37 * 70, 5), 37, 70);
        Matrix t = a.transpose();
        assertEquals(70, t.rows());
        assertEquals(37, t.columns());
        for (int r = 0; r < 37; r++) {
            for (int c = 0; c < 70; c++) {
                assertEquals(a.get(r, c), t.get(c, r));
            }
        }
        assertEquals(a, t.transpose());
    }

    @Test
    void plusMinusAndScaledWorkNumberByNumberAndNeverChangeTheMatrix() {
        Matrix a = new Matrix(new float[] {1, 2, 3, 4, 5, 6}, 2, 3);
        Matrix b = new Matrix(new float[] {6, 5, 4, 3, 2, 1}, 2, 3);
        assertEquals(new Matrix(new float[] {7, 7, 7, 7, 7, 7}, 2, 3), a.plus(b));
        assertEquals(new Matrix(new float[] {-5, -3, -1, 1, 3, 5}, 2, 3), a.minus(b));
        assertEquals(new Matrix(new float[] {2, 4, 6, 8, 10, 12}, 2, 3), a.scaled(2f));
        assertEquals(new Matrix(new float[] {1, 2, 3, 4, 5, 6}, 2, 3), a, "an operation changed its matrix");
        // a small product by hand: (2 x 3) times (3 x 1)
        assertEquals(new Matrix(new float[] {14, 32}, 2, 1), a.times(new Matrix(new float[] {1, 2, 3}, 3, 1)));
    }

    @Test
    void aMatrixIsAViewOfItsArrayAndCopyOfIsNot() {
        float[] numbers = {1, 2, 3, 4, 5, 6, 7, 8};
        Tensor tensor = new Tensor(numbers, 2, 4);
        assertSame(numbers, tensor.asMatrix(2, 4).data(), "asMatrix must not copy");
        Matrix piece = Matrix.copyOf(numbers, 2, 2, 2);
        assertEquals(new Matrix(new float[] {3, 4, 5, 6}, 2, 2), piece);
        float[] target = new float[6];
        piece.copyInto(target, 1);
        assertArrayEquals(new float[] {0, 3, 4, 5, 6, 0}, target, 0f);
    }

    @Test
    void wrongSizesAreRefused() {
        Matrix a = new Matrix(new float[6], 2, 3);
        assertThrows(IllegalArgumentException.class, () -> new Matrix(new float[6], 4, 2));
        assertThrows(IllegalArgumentException.class, () -> a.times(a));  // 3 columns against 2 rows
        assertThrows(IllegalArgumentException.class, () -> a.plus(a.transpose()));
        assertThrows(IllegalArgumentException.class, () -> a.minus(a.transpose()));
        assertThrows(IndexOutOfBoundsException.class, () -> a.get(2, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> a.get(0, 3));  // inside the array, outside the row
        assertThrows(IndexOutOfBoundsException.class, () -> Matrix.copyOf(new float[] {1f, 2f}, 0, 2, 2));  // too short
        assertThrows(IndexOutOfBoundsException.class, () -> Matrix.copyOf(new float[4], -1, 1, 2));
    }
}
