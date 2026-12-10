package smalljson.math;

/**
 * Matrix multiplication with plain loops: what {@link Matrix#times} uses when Java runs without its vector module
 * (Python leaves this work to NumPy, which calls a math library).
 *
 * <p>C = A . B, every table stored row after row. The loops are arranged so that the innermost one runs along a row
 * of B and a row of C at the same time: "add a times this row of B to that row of C". Java's compiler turns such a
 * loop into vector instructions, which handle several numbers at once. Four rows of C are done together, so each
 * row of B is read once for four rows. Rows of C are shared out between the threads.
 *
 * <p>Each number of C is the sum over k in order: k = 0, 1, 2, ... So the result never depends on the number of
 * threads.
 */
final class MatMul implements MatrixProduct {
    private static final int COLUMNS = 512;  // columns of C (and B) worked on at once
    private static final int DEPTH = 256;  // rows of B (columns of A) worked on at once: the block of B stays in cache
    private static final int ROWS_PER_THREAD = 4;

    /** The plain loops: on all threads, or on this thread only. */
    @Override
    public float[] multiply(float[] a, float[] b, int m, int k, int n, boolean allThreads) {
        float[] c = new float[m * n];
        if (allThreads) {
            Threads.parallelFor(m, ROWS_PER_THREAD, (start, end) -> rows(a, b, c, k, n, start, end));
        } else {
            rows(a, b, c, k, n, 0, m);
        }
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
}
