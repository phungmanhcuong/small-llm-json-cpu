package smalljson.parts.values;

import java.util.Arrays;

/**
 * A mask with its own flags for each row of a batch: for prompts of different lengths, where the padding must not
 * be looked at. Each row's flags are (queries x keys), row after row. The flags are copied in and never handed
 * out, so the mask never changes.
 */
public final class PaddedMask extends AttentionMask {
    private final boolean[][] flags;
    private final int queries;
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
        this.queries = flags[0].length / keys;
    }

    /** Whether, in this row of the batch, the query may look at the key. */
    public boolean allows(int row, int query, int key) {
        if (row < 0 || row >= flags.length || query < 0 || query >= queries || key < 0 || key >= keys) {
            throw new IndexOutOfBoundsException("row " + row + ", query " + query + ", key " + key + " is outside " + this);
        }
        return flags[row][query * keys + key];
    }

    @Override
    public boolean allows(int row, int query, int key, int queries, int keys) {
        checkFits(flags.length, queries, keys);
        return allows(row, query, key);
    }

    @Override
    protected boolean sameForEveryRow() {
        return false;
    }

    @Override
    protected void checkFits(int batch, int queries, int keys) {
        if (batch != flags.length) {
            throw new IllegalArgumentException("the mask has flags for " + flags.length + " rows, but the batch has "
                                               + batch);
        }
        if (queries != this.queries || keys != this.keys) {
            throw new IllegalArgumentException("the mask must be (new tokens x all tokens): it is " + this.queries
                                               + " x " + this.keys + ", but attention has " + queries + " x " + keys);
        }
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
        return "PaddedMask(" + flags.length + " rows, " + queries + " x " + keys + ")";
    }
}
