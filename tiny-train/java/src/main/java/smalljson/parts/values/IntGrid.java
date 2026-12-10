package smalljson.parts.values;

import java.util.Arrays;

/**
 * A table of whole numbers: some rows, all of the same width. It is the parent of {@link TokenIds} and
 * {@link Positions}, which share everything here: copying what they are given, the size checks, reading a cell.
 * A grid never changes once it is made.
 *
 * <p>Nothing takes "an IntGrid": the embedding takes TokenIds and the rotary positions take Positions, so the
 * compiler stops anyone from passing one for the other.
 */
public abstract class IntGrid {
    private final String what;
    private final int[][] cells;
    private final int width;

    /**
     * A copy of the rows, which must all have the same width; no number may be below 0. There must be at least one
     * row. {@code what} names the numbers in messages: "token numbers" or "positions".
     */
    protected IntGrid(String what, int[][] rows) {
        this.what = what;
        if (rows.length == 0) {
            throw new IllegalArgumentException(what + ": give at least one row");
        }
        width = rows[0].length;
        if (width == 0) {
            throw new IllegalArgumentException(what + ": give at least one number in every row");
        }
        cells = new int[rows.length][];
        for (int row = 0; row < rows.length; row++) {
            if (rows[row].length != width) {
                throw new IllegalArgumentException(what + ": row " + row + " has " + rows[row].length
                                                   + " numbers, but row 0 has " + width);
            }
            cells[row] = rows[row].clone();
            for (int value : cells[row]) {
                if (value < 0) {
                    throw new IllegalArgumentException(what + ": " + value + " is below 0");
                }
            }
        }
    }

    public final int rows() {
        return cells.length;
    }

    /** How many numbers each row has. */
    public final int width() {
        return width;
    }

    public final int at(int row, int t) {
        return cells[row][t];
    }

    /** The last number of every row. */
    public final int[] lastColumn() {
        int[] last = new int[cells.length];
        for (int row = 0; row < last.length; row++) {
            last[row] = cells[row][width - 1];
        }
        return last;
    }

    /** All the numbers in one array, row after row. */
    public final int[] flat() {
        int[] flat = new int[cells.length * width];
        for (int row = 0; row < cells.length; row++) {
            System.arraycopy(cells[row], 0, flat, row * width, width);
        }
        return flat;
    }

    /** The rows as new arrays. */
    public final int[][] toArray() {
        int[][] copy = new int[cells.length][];
        for (int row = 0; row < copy.length; row++) {
            copy[row] = cells[row].clone();
        }
        return copy;
    }

    /** Equal: the same kind of grid with the same numbers. Token numbers never equal positions. */
    @Override
    public final boolean equals(Object o) {
        return o instanceof IntGrid other && getClass() == other.getClass() && Arrays.deepEquals(cells, other.cells);
    }

    @Override
    public final int hashCode() {
        return Arrays.deepHashCode(cells);
    }

    /** For example "token numbers [[7, 8, 9], [0, 5, 6]]". */
    @Override
    public final String toString() {
        return what + " " + Arrays.deepToString(cells);
    }
}
