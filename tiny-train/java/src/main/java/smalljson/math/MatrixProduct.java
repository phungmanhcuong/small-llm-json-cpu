package smalljson.math;

/**
 * One way of working out a matrix product. There are two: {@link MatMul} (plain loops) and {@link VectorMatMul}
 * (the JDK's vector API). {@link Matrix} picks one when the program starts and then calls it without knowing which
 * one it has.
 */
interface MatrixProduct {
    /**
     * C (m x n) = A (m x k) . B (k x n), every table row after row; on all threads when {@code allThreads}. Each
     * number of C must be the sum over k in order, so the result does not depend on the number of threads.
     */
    float[] multiply(float[] a, float[] b, int m, int k, int n, boolean allThreads);
}
