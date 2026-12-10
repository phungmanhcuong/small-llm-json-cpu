package smalljson.math;

import java.util.Arrays;

/**
 * A table of 32-bit numbers with rows and columns, and the operations of matrix arithmetic. Java does not let a
 * class define its own operators, so they are methods: {@code a.times(b)} for A . B, {@code a.transpose()}, {@code a.plus(b)},
 * {@code a.minus(b)}, {@code a.scaled(2f)}.
 *
 * <p>The numbers sit in one array, row after row: the number in row r, column c is {@code data[r * columns + c]}.
 * A Matrix does not copy the array it is given: {@link Tensor#asMatrix} hands out a tensor's own numbers as a
 * table, at no cost. An operation never changes its matrix; it returns a new one.
 *
 * <p>A Matrix is plain numbers: it does not remember how it was made, so no gradient flows through it. Only a
 * {@link Tensor} does that. The model's operations use matrices inside, for the multiplying, and return tensors.
 *
 * <p>{@link #times} is the work that takes almost all of a training step. It hands the arrays to a
 * {@link MatrixProduct}: the fast vector loops when Java has them, the plain loops otherwise.
 */
public final class Matrix {
    /**
     * Whether the faster product ({@link VectorMatMul}) can run: Java was started with
     * {@code --add-modules jdk.incubator.vector}. Without it, the plain loops of {@link MatMul} do the work.
     */
    public static final boolean VECTORS = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();

    /** The product in use, chosen once: every {@link #times} goes through it. */
    private static final MatrixProduct PRODUCT = VECTORS ? new VectorMatMul() : new MatMul();

    private final float[] data;
    private final int rows;
    private final int columns;

    /** The array as a (rows x columns) table. The array is used as it is, not copied. */
    public Matrix(float[] data, int rows, int columns) {
        if (rows < 0 || columns < 0 || (long) rows * columns != data.length) {
            throw new IllegalArgumentException("a " + rows + " x " + columns + " matrix does not hold " + data.length
                                               + " numbers");
        }
        this.data = data;
        this.rows = rows;
        this.columns = columns;
    }

    /** A copy of one (rows x columns) table out of a longer array, starting at number {@code from}. */
    public static Matrix copyOf(float[] source, int from, int rows, int columns) {
        if (from < 0 || rows < 0 || columns < 0 || (long) from + (long) rows * columns > source.length) {
            throw new IndexOutOfBoundsException("a " + rows + " x " + columns + " table from number " + from
                                                + " does not lie inside an array of " + source.length);
        }
        return new Matrix(Arrays.copyOfRange(source, from, from + rows * columns), rows, columns);
    }

    public int rows() {
        return rows;
    }

    public int columns() {
        return columns;
    }

    /** The numbers, row after row: the matrix's own array, so do not change it. */
    public float[] data() {
        return data;
    }

    public float get(int row, int column) {
        if (row < 0 || row >= rows || column < 0 || column >= columns) {
            throw new IndexOutOfBoundsException("(" + row + ", " + column + ") is outside a " + rows + " x " + columns
                                                + " matrix");
        }
        return data[row * columns + column];
    }

    /** The matrix product A . B on all threads: (m x k) times (k x n) gives (m x n). */
    public Matrix times(Matrix other) {
        return product(other, true);
    }

    /** The same on this thread only (for many small products that are themselves shared out between threads). */
    public Matrix timesHere(Matrix other) {
        return product(other, false);
    }

    private Matrix product(Matrix other, boolean allThreads) {
        if (columns != other.rows) {
            throw new IllegalArgumentException("cannot multiply " + this + " by " + other + ": the first one's columns "
                                               + "must match the second one's rows");
        }
        return new Matrix(PRODUCT.multiply(data, other.data, rows, columns, other.columns, allThreads), rows,
                          other.columns);
    }

    /** Rows become columns: (rows x columns) gives (columns x rows). Big tables on all threads. */
    public Matrix transpose() {
        float[] t = new float[data.length];
        int block = 32;  // in small squares, so both tables are read and written near where they were last touched
        int bands = (rows + block - 1) / block;
        Threads.parallelFor(bands, Math.max(1, (1 << 16) / Math.max(1, block * columns)), (first, last) -> {
            for (int r0 = first * block; r0 < Math.min(rows, last * block); r0 += block) {
                for (int c0 = 0; c0 < columns; c0 += block) {
                    int r1 = Math.min(rows, r0 + block);
                    int c1 = Math.min(columns, c0 + block);
                    for (int r = r0; r < r1; r++) {
                        for (int c = c0; c < c1; c++) {
                            t[c * rows + r] = data[r * columns + c];
                        }
                    }
                }
            }
        });
        return new Matrix(t, columns, rows);
    }

    /** A + B, number by number. */
    public Matrix plus(Matrix other) {
        sameSize(other);
        float[] sum = new float[data.length];
        for (int i = 0; i < sum.length; i++) {
            sum[i] = data[i] + other.data[i];
        }
        return new Matrix(sum, rows, columns);
    }

    /** A - B, number by number. */
    public Matrix minus(Matrix other) {
        sameSize(other);
        float[] difference = new float[data.length];
        for (int i = 0; i < difference.length; i++) {
            difference[i] = data[i] - other.data[i];
        }
        return new Matrix(difference, rows, columns);
    }

    /** Every number times {@code factor}. */
    public Matrix scaled(float factor) {
        float[] product = new float[data.length];
        for (int i = 0; i < product.length; i++) {
            product[i] = data[i] * factor;
        }
        return new Matrix(product, rows, columns);
    }

    /** Writes the numbers into a longer array, starting at number {@code at}. */
    public void copyInto(float[] target, int at) {
        System.arraycopy(data, 0, target, at, data.length);
    }

    private void sameSize(Matrix other) {
        if (rows != other.rows || columns != other.columns) {
            throw new IllegalArgumentException(this + " and " + other + " must have the same size");
        }
    }

    /** Two matrices are equal when they have the same size and the same numbers. */
    @Override
    public boolean equals(Object o) {
        return o instanceof Matrix other && rows == other.rows && columns == other.columns
               && Arrays.equals(data, other.data);
    }

    @Override
    public int hashCode() {
        return 31 * (31 * rows + columns) + Arrays.hashCode(data);
    }

    @Override
    public String toString() {
        return "Matrix(" + rows + " x " + columns + ")";
    }
}
