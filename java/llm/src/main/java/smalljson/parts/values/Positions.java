package smalljson.parts.values;

/**
 * Where each token of a batch stands in its text: 0 for the first, 1 for the second, ... The rotary positions
 * turn these into angles. Padding on the left does not count, so two rows of different lengths can end at the same
 * place with different positions.
 */
public final class Positions extends IntGrid {
    public Positions(int[][] rows) {
        super("positions", rows);
    }

    /** start, start + 1, start + 2, ... in every row: a text that stands after {@code start} earlier tokens. */
    public static Positions counting(int rows, int width, int start) {
        int[][] grid = new int[rows][width];
        for (int row = 0; row < rows; row++) {
            for (int t = 0; t < width; t++) {
                grid[row][t] = start + t;
            }
        }
        return new Positions(grid);
    }

    /** The positions of one more token per row: each row's last position plus 1, one column wide. */
    public Positions next() {
        int[][] grid = new int[rows()][];
        for (int row = 0; row < grid.length; row++) {
            grid[row] = new int[] {at(row, width() - 1) + 1};
        }
        return new Positions(grid);
    }
}
