package smalljson.engine;

import smalljson.util.Threads;

/**
 * Matrix multiplication, the work that takes almost all of a training step (Python leaves it to NumPy, which calls
 * a math library).
 *
 * <p>C = A . B, every table stored row after row. The loops are arranged so that the innermost one runs along a row
 * of B and a row of C at the same time: "add a times this row of B to that row of C". Java's compiler turns such a
 * loop into vector instructions, which handle several numbers at once. Four rows of C are done together, so each
 * row of B is read once for four rows. Rows of C are shared out between the threads.
 *
 * <p>Each number of C is the sum over k in order: k = 0, 1, 2, ... So the result never depends on the number of
 * threads.
 */
public final class MatMul {
    private static final int COLUMNS = 512;  // columns of C (and B) worked on at once
    private static final int DEPTH = 256;  // rows of B (columns of A) worked on at once: the block of B stays in cache
    private static final int ROWS_PER_THREAD = 4;

    private MatMul() {
    }

    /**
     * Whether the faster multiply of {@link VectorMatMul} can run: Java was started with
     * {@code --add-modules jdk.incubator.vector}. Without it, the plain loops below do the work.
     */
    public static final boolean VECTORS = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();

    /** C (m x n) = A (m x k) . B (k x n). */
    public static float[] multiply(float[] a, float[] b, int m, int k, int n) {
        if (VECTORS) {
            return VectorMatMul.multiply(a, b, m, k, n, true);
        }
        return plainMultiply(a, b, m, k, n);
    }

    /** The same with the plain loops, even when the vector loops could run (the tests compare the two). */
    static float[] plainMultiply(float[] a, float[] b, int m, int k, int n) {
        float[] c = new float[m * n];
        Threads.parallelFor(m, ROWS_PER_THREAD, (start, end) -> rows(a, b, c, k, n, start, end));
        return c;
    }

    /** The same on this thread only (for many small products that are themselves shared out between threads). */
    public static float[] multiplyHere(float[] a, float[] b, int m, int k, int n) {
        if (VECTORS) {
            return VectorMatMul.multiply(a, b, m, k, n, false);
        }
        float[] c = new float[m * n];
        rows(a, b, c, k, n, 0, m);
        return c;
    }

    /** Rows start to end of C. */
    private static void rows(float[] a, float[] b, float[] c, int k, int n, int start, int end) {
        float[] c0 = new float[Math.min(COLUMNS, n)];
        float[] c1 = new float[c0.length];
        float[] c2 = new float[c0.length];
        float[] c3 = new float[c0.length];
        for (int j0 = 0; j0 < n; j0 += COLUMNS) {
            int width = Math.min(COLUMNS, n - j0);
            for (int k0 = 0; k0 < k; k0 += DEPTH) {
                int k1 = Math.min(k, k0 + DEPTH);
                int i = start;
                for (; i + 4 <= end; i += 4) {
                    System.arraycopy(c, i * n + j0, c0, 0, width);
                    System.arraycopy(c, (i + 1) * n + j0, c1, 0, width);
                    System.arraycopy(c, (i + 2) * n + j0, c2, 0, width);
                    System.arraycopy(c, (i + 3) * n + j0, c3, 0, width);
                    for (int kk = k0; kk < k1; kk++) {
                        float a0 = a[i * k + kk];
                        float a1 = a[(i + 1) * k + kk];
                        float a2 = a[(i + 2) * k + kk];
                        float a3 = a[(i + 3) * k + kk];
                        int row = kk * n + j0;
                        for (int j = 0; j < width; j++) {
                            float bj = b[row + j];
                            c0[j] += a0 * bj;
                            c1[j] += a1 * bj;
                            c2[j] += a2 * bj;
                            c3[j] += a3 * bj;
                        }
                    }
                    System.arraycopy(c0, 0, c, i * n + j0, width);
                    System.arraycopy(c1, 0, c, (i + 1) * n + j0, width);
                    System.arraycopy(c2, 0, c, (i + 2) * n + j0, width);
                    System.arraycopy(c3, 0, c, (i + 3) * n + j0, width);
                }
                for (; i < end; i++) {  // the last 1 to 3 rows
                    System.arraycopy(c, i * n + j0, c0, 0, width);
                    for (int kk = k0; kk < k1; kk++) {
                        float a0 = a[i * k + kk];
                        int row = kk * n + j0;
                        for (int j = 0; j < width; j++) {
                            c0[j] += a0 * b[row + j];
                        }
                    }
                    System.arraycopy(c0, 0, c, i * n + j0, width);
                }
            }
        }
    }

    /** The transpose of a (rows x columns) table: (columns x rows), big tables on all threads. */
    public static float[] transpose(float[] a, int rows, int columns) {
        float[] t = new float[a.length];
        int block = 32;  // in small squares, so both tables are read and written near where they were last touched
        int bands = (rows + block - 1) / block;
        Threads.parallelFor(bands, Math.max(1, (1 << 16) / Math.max(1, block * columns)), (first, last) -> {
            for (int r0 = first * block; r0 < Math.min(rows, last * block); r0 += block) {
                for (int c0 = 0; c0 < columns; c0 += block) {
                    int r1 = Math.min(rows, r0 + block);
                    int c1 = Math.min(columns, c0 + block);
                    for (int r = r0; r < r1; r++) {
                        for (int c = c0; c < c1; c++) {
                            t[c * rows + r] = a[r * columns + c];
                        }
                    }
                }
            }
        });
        return t;
    }
}
