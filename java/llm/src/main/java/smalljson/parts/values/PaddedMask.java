package smalljson.parts.values;

import java.util.Arrays;

/**
 * A mask with its own flags for each row of a batch: for prompts of different lengths, where the padding must not
 * be looked at. Each row's flags are (queries x keys), row after row. The flags are copied in, so the mask never
 * changes.
 */
public final class PaddedMask extends AttentionMask {
    private final boolean[][] flags;
    private final int keys;

    /** One array of flags per row of the batch, each (queries x keys) with this many keys. */
    public PaddedMask(boolean[][] flags, int keys) {
        if (flags.length == 0 || keys <= 0) {
            throw new IllegalArgumentException("give at least one row of flags, and at least one key");
        }
        this.flags = new boolean[flags.length][];
        for (int row = 0; row < flags.length; row++) {
            if (flags[row].length == 0 || flags[row].length % keys != 0 || flags[row].length != flags[0].length) {
                throw new IllegalArgumentException("every row of the mask must be (queries x " + keys + ") flags");
            }
            this.flags[row] = flags[row].clone();
        }
        this.keys = keys;
    }

    /** Whether, in this row of the batch, the query may look at the key. */
    public boolean allows(int row, int query, int key) {
        return flags[row][query * keys + key];
    }

    @Override
    protected boolean[][] flags(int batch, int queries, int keys) {
        if (keys != this.keys) {
            throw new IllegalArgumentException("the mask must be (new tokens x all tokens)");
        }
        return flags;  // attention reads them and changes nothing
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof PaddedMask other && keys == other.keys && Arrays.deepEquals(flags, other.flags);
    }

    @Override
    public int hashCode() {
        return 31 * keys + Arrays.deepHashCode(flags);
    }

    @Override
    public String toString() {
        return "PaddedMask(" + flags.length + " rows, " + flags[0].length / keys + " x " + keys + ")";
    }
}
