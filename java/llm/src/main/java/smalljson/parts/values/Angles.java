package smalljson.parts.values;

import java.util.Arrays;

/**
 * The cos and sin of every rotary angle of a batch: for each row and each token, one angle per number of an
 * attention head. Both tables are (rows, length, numbers per head), row after row; the same angles serve every
 * head. {@code RotaryEmbedding} makes them from the positions; attention turns its queries and keys by them.
 */
public final class Angles {
    private final float[] cos;
    private final float[] sin;
    private final int rows;
    private final int length;
    private final int headDim;

    /** The two tables are used as they are, not copied: they are made once per run of the model, for this. */
    public Angles(float[] cos, float[] sin, int rows, int length, int headDim) {
        if (rows < 0 || length < 0 || headDim < 0 || cos.length != (long) rows * length * headDim
            || sin.length != cos.length) {
            throw new IllegalArgumentException("cos and sin must each hold (rows x length x numbers per head) numbers");
        }
        this.cos = cos;
        this.sin = sin;
        this.rows = rows;
        this.length = length;
        this.headDim = headDim;
    }

    public int rows() {
        return rows;
    }

    /** How many tokens each row has. */
    public int length() {
        return length;
    }

    /** How many numbers one attention head has. */
    public int headDim() {
        return headDim;
    }

    /** The cos table: its own array, for the loop that turns the numbers. Do not change it. */
    public float[] cos() {
        return cos;
    }

    /** The sin table: its own array, for the loop that turns the numbers. Do not change it. */
    public float[] sin() {
        return sin;
    }

    /** Where the angles of one token start in both tables. */
    public int at(int row, int t) {
        if (row < 0 || row >= rows || t < 0 || t >= length) {
            throw new IndexOutOfBoundsException("row " + row + ", token " + t + " is outside " + this);
        }
        return (row * length + t) * headDim;
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof Angles other && rows == other.rows && length == other.length && headDim == other.headDim
               && Arrays.equals(cos, other.cos) && Arrays.equals(sin, other.sin);
    }

    @Override
    public int hashCode() {
        return 31 * Arrays.hashCode(cos) + Arrays.hashCode(sin);
    }

    @Override
    public String toString() {
        return "Angles(" + rows + " rows, " + length + " tokens, " + headDim + " numbers per head)";
    }
}
