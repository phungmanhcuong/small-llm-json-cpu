package smalljson.engine;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import smalljson.util.Threads;

/**
 * The fast loops, with the JDK's vector API (an "incubator" module of Java 17: start Java with
 * {@code --add-modules jdk.incubator.vector}). {@link MatMul} and {@link AdamW} use them when that module is there.
 *
 * <p>Matrix multiply, C = A . B, all tables row after row. B is first copied into "panels" of 16 columns (4 vectors
 * of 4 numbers on an ARM or Apple CPU), so that the numbers the inner loop needs sit next to each other. Then each
 * small block of C, 4 rows by 16 columns, is kept in 16 vector registers while the loop runs down the shared length
 * k: per step it reads 4 vectors of B and 4 numbers of A and does 16 fused multiply-adds ("fma": a * b + c with one
 * rounding). Rows of C are shared out between the threads. The last panel, when C's width is not a multiple of 16,
 * is worked out in a small padded buffer the same way.
 *
 * <p>Each number of C is the sum over k in order (one fma after another), so the result never depends on the number
 * of threads. It differs from the plain loop in {@link MatMul} in the last bits only: an fma rounds once where a
 * multiply and an add round twice.
 */
final class VectorMatMul {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();
    private static final int ROWS = 4;  // rows of C in one small block
    private static final int PANEL = 4 * LANES;  // columns of C in one small block (4 vectors)
    private static final int DEPTH = 256;  // the part of k done in one pass, so a panel of B stays in the cache

    private VectorMatMul() {
    }

    /**
     * C (m x n) = A (m x k) . B (k x n); on all threads when {@code parallel}. All of B is packed first, then each
     * thread takes some rows of C and goes through every pass of the shared length k for them: the threads never wait
     * for each other between passes.
     */
    static float[] multiply(float[] a, float[] b, int m, int k, int n, boolean parallel) {
        float[] c = new float[m * n];
        int panels = (n + PANEL - 1) / PANEL;
        int blocks = (m + ROWS - 1) / ROWS;
        int passes = (k + DEPTH - 1) / DEPTH;
        float[][] packed = new float[passes][];
        Threads.Range packing = (first, last) -> {
            for (int pass = first; pass < last; pass++) {
                packed[pass] = pack(b, n, pass * DEPTH, Math.min(DEPTH, k - pass * DEPTH), panels);
            }
        };
        Threads.Range work = (first, last) -> {
            float[] scratch = new float[ROWS * PANEL];
            for (int pass = 0; pass < passes; pass++) {  // the passes in order: each number of C adds up k in order
                int k0 = pass * DEPTH;
                for (int block = first; block < last; block++) {
                    rows(a, packed[pass], c, k, n, k0, Math.min(DEPTH, k - k0), panels, block * ROWS,
                         Math.min(m, block * ROWS + ROWS), scratch);
                }
            }
        };
        if (parallel) {
            Threads.parallelFor(passes, 1, packing);
            Threads.parallelFor(blocks, 1, work);
        } else {
            packing.run(0, passes);
            work.run(0, blocks);
        }
        return c;
    }

    /** Rows k0 to k0 + depth of B, cut into panels of PANEL columns: panel p, then row, then column. */
    private static float[] pack(float[] b, int n, int k0, int depth, int panels) {
        float[] packed = new float[panels * depth * PANEL];
        for (int p = 0; p < panels; p++) {
            int j0 = p * PANEL;
            int width = Math.min(PANEL, n - j0);
            for (int kk = 0; kk < depth; kk++) {
                System.arraycopy(b, (k0 + kk) * n + j0, packed, (p * depth + kk) * PANEL, width);
            }
        }
        return packed;
    }

    /** Adds this pass's part of the sums to rows r0 to r1 of C (at most 4 rows). */
    private static void rows(float[] a, float[] packed, float[] c, int k, int n, int k0, int depth, int panels,
                             int r0, int r1, float[] scratch) {
        for (int p = 0; p < panels; p++) {
            int j0 = p * PANEL;
            int width = Math.min(PANEL, n - j0);
            int from = p * depth * PANEL;
            if (width == PANEL) {
                block(a, r0 * k + k0, k, r1 - r0, packed, from, depth, c, r0 * n + j0, n);
            } else {  // the last, narrower panel: in a buffer as wide as a panel, padded with zeros
                java.util.Arrays.fill(scratch, 0f);
                for (int r = r0; r < r1; r++) {
                    System.arraycopy(c, r * n + j0, scratch, (r - r0) * PANEL, width);
                }
                block(a, r0 * k + k0, k, r1 - r0, packed, from, depth, scratch, 0, PANEL);
                for (int r = r0; r < r1; r++) {
                    System.arraycopy(scratch, (r - r0) * PANEL, c, r * n + j0, width);
                }
            }
        }
    }

    /** {@code rows} rows (1 to 4) of A, starting at a0, times one panel, added to C at c0 (rows {@code stride} apart). */
    private static void block(float[] a, int a0, int k, int rows, float[] packed, int from, int depth, float[] c, int c0,
                              int stride) {
        if (rows == ROWS) {
            fourRows(a, a0, k, packed, from, depth, c, c0, stride);
        } else {
            for (int r = 0; r < rows; r++) {
                oneRow(a, a0 + r * k, packed, from, depth, c, c0 + r * stride);
            }
        }
    }

    /** The main case: 4 rows by 4 vectors of C, in 16 registers. */
    private static void fourRows(float[] a, int a0, int k, float[] packed, int from, int depth, float[] c, int c0,
                                 int stride) {
        int c1 = c0 + stride;
        int c2 = c1 + stride;
        int c3 = c2 + stride;
        FloatVector s00 = FloatVector.fromArray(SPECIES, c, c0);
        FloatVector s01 = FloatVector.fromArray(SPECIES, c, c0 + LANES);
        FloatVector s02 = FloatVector.fromArray(SPECIES, c, c0 + 2 * LANES);
        FloatVector s03 = FloatVector.fromArray(SPECIES, c, c0 + 3 * LANES);
        FloatVector s10 = FloatVector.fromArray(SPECIES, c, c1);
        FloatVector s11 = FloatVector.fromArray(SPECIES, c, c1 + LANES);
        FloatVector s12 = FloatVector.fromArray(SPECIES, c, c1 + 2 * LANES);
        FloatVector s13 = FloatVector.fromArray(SPECIES, c, c1 + 3 * LANES);
        FloatVector s20 = FloatVector.fromArray(SPECIES, c, c2);
        FloatVector s21 = FloatVector.fromArray(SPECIES, c, c2 + LANES);
        FloatVector s22 = FloatVector.fromArray(SPECIES, c, c2 + 2 * LANES);
        FloatVector s23 = FloatVector.fromArray(SPECIES, c, c2 + 3 * LANES);
        FloatVector s30 = FloatVector.fromArray(SPECIES, c, c3);
        FloatVector s31 = FloatVector.fromArray(SPECIES, c, c3 + LANES);
        FloatVector s32 = FloatVector.fromArray(SPECIES, c, c3 + 2 * LANES);
        FloatVector s33 = FloatVector.fromArray(SPECIES, c, c3 + 3 * LANES);
        int a1 = a0 + k;
        int a2 = a1 + k;
        int a3 = a2 + k;
        int at = from;
        for (int kk = 0; kk < depth; kk++, at += PANEL) {
            FloatVector b0 = FloatVector.fromArray(SPECIES, packed, at);
            FloatVector b1 = FloatVector.fromArray(SPECIES, packed, at + LANES);
            FloatVector b2 = FloatVector.fromArray(SPECIES, packed, at + 2 * LANES);
            FloatVector b3 = FloatVector.fromArray(SPECIES, packed, at + 3 * LANES);
            FloatVector x = FloatVector.broadcast(SPECIES, a[a0 + kk]);
            s00 = x.fma(b0, s00);
            s01 = x.fma(b1, s01);
            s02 = x.fma(b2, s02);
            s03 = x.fma(b3, s03);
            x = FloatVector.broadcast(SPECIES, a[a1 + kk]);
            s10 = x.fma(b0, s10);
            s11 = x.fma(b1, s11);
            s12 = x.fma(b2, s12);
            s13 = x.fma(b3, s13);
            x = FloatVector.broadcast(SPECIES, a[a2 + kk]);
            s20 = x.fma(b0, s20);
            s21 = x.fma(b1, s21);
            s22 = x.fma(b2, s22);
            s23 = x.fma(b3, s23);
            x = FloatVector.broadcast(SPECIES, a[a3 + kk]);
            s30 = x.fma(b0, s30);
            s31 = x.fma(b1, s31);
            s32 = x.fma(b2, s32);
            s33 = x.fma(b3, s33);
        }
        s00.intoArray(c, c0);
        s01.intoArray(c, c0 + LANES);
        s02.intoArray(c, c0 + 2 * LANES);
        s03.intoArray(c, c0 + 3 * LANES);
        s10.intoArray(c, c1);
        s11.intoArray(c, c1 + LANES);
        s12.intoArray(c, c1 + 2 * LANES);
        s13.intoArray(c, c1 + 3 * LANES);
        s20.intoArray(c, c2);
        s21.intoArray(c, c2 + LANES);
        s22.intoArray(c, c2 + 2 * LANES);
        s23.intoArray(c, c2 + 3 * LANES);
        s30.intoArray(c, c3);
        s31.intoArray(c, c3 + LANES);
        s32.intoArray(c, c3 + 2 * LANES);
        s33.intoArray(c, c3 + 3 * LANES);
    }

    /** One row by 4 vectors (the last 1 to 3 rows of C). */
    private static void oneRow(float[] a, int a0, float[] packed, int from, int depth, float[] c, int c0) {
        FloatVector s0 = FloatVector.fromArray(SPECIES, c, c0);
        FloatVector s1 = FloatVector.fromArray(SPECIES, c, c0 + LANES);
        FloatVector s2 = FloatVector.fromArray(SPECIES, c, c0 + 2 * LANES);
        FloatVector s3 = FloatVector.fromArray(SPECIES, c, c0 + 3 * LANES);
        int at = from;
        for (int kk = 0; kk < depth; kk++, at += PANEL) {
            FloatVector x = FloatVector.broadcast(SPECIES, a[a0 + kk]);
            s0 = x.fma(FloatVector.fromArray(SPECIES, packed, at), s0);
            s1 = x.fma(FloatVector.fromArray(SPECIES, packed, at + LANES), s1);
            s2 = x.fma(FloatVector.fromArray(SPECIES, packed, at + 2 * LANES), s2);
            s3 = x.fma(FloatVector.fromArray(SPECIES, packed, at + 3 * LANES), s3);
        }
        s0.intoArray(c, c0);
        s1.intoArray(c, c0 + LANES);
        s2.intoArray(c, c0 + 2 * LANES);
        s3.intoArray(c, c0 + 3 * LANES);
    }

    /**
     * One piece of an AdamW step (numbers start to end), in exactly the order of {@link AdamW}'s plain loop, operation
     * by operation and with no fma, so both give the same bits as the Python version.
     */
    static void adamw(float[] data, float[] grad, float[] m, float[] v, int start, int end, boolean decay,
                      float keep, float keep1, float keep2, float beta2, float rootCorrection, float eps,
                      float stepSize) {
        int i = start;
        for (; i + LANES <= end; i += LANES) {
            FloatVector g = FloatVector.fromArray(SPECIES, grad, i);
            FloatVector d = FloatVector.fromArray(SPECIES, data, i);
            if (decay) {
                d = d.mul(keep);
            }
            FloatVector first = FloatVector.fromArray(SPECIES, m, i);
            first = first.add(g.sub(first).mul(keep1));  // m + (1 - beta1) * (grad - m)
            FloatVector second = FloatVector.fromArray(SPECIES, v, i).mul(beta2).add(g.mul(keep2).mul(g));
            FloatVector bottom = second.lanewise(VectorOperators.SQRT).div(rootCorrection).add(eps);
            first.intoArray(m, i);
            second.intoArray(v, i);
            d.sub(first.mul(stepSize).div(bottom)).intoArray(data, i);
        }
        AdamW.plainUpdate(data, grad, m, v, i, end, decay, keep, keep1, keep2, beta2, rootCorrection, eps, stepSize);
    }
}
