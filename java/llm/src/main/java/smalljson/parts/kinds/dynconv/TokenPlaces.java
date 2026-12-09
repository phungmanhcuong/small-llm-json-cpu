package smalljson.parts.kinds.dynconv;

/**
 * What the convolutions of one model share: the positions of the tokens of the current run, row after row. A plain
 * object, not a Module, so it holds no weights and is not saved.
 */
public final class TokenPlaces {
    private int[] now;
    private int rows;
    private int width;

    void record(int[] places, int rows, int width) {
        this.now = places;
        this.rows = rows;
        this.width = width;
    }

    /** The positions of the current run, rows * width numbers; refuses a run of another shape. */
    int[] now(int rows, int width) {
        if (now == null || this.rows != rows || this.width != width) {
            throw new IllegalStateException("the convolution got no positions for this run "
                                            + "(does the model run its rotary step?)");
        }
        return now;
    }
}
