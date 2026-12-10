package smalljson.parts.values;

/**
 * What each token may look at in attention. A mask answers one question ({@link #allows}): in this row of the
 * batch, may the token at place {@code query} look at the token at place {@code key}? There are two kinds:
 *
 * <ul>
 *   <li>{@link CausalMask}: a token sees itself and every token before it, never ahead. Training uses it.</li>
 *   <li>PaddedMask (in the full version, for testing): flags worked out for each row of a batch, for prompts of
 *       different lengths.</li>
 * </ul>
 *
 * Attention does not know which kind it has. It calls {@link #rows} once and gets the answers as plain arrays, so
 * its loop over every score reads an array and calls no method.
 */
public abstract class AttentionMask {
    /**
     * Whether, in this row of the batch, the query may look at the key. There are {@code queries} queries and
     * {@code keys} keys. {@code keys} can be more than {@code queries}: when writing an answer, the new tokens also
     * look at the earlier ones, whose keys are kept in the cache; the queries are then the last of the keys.
     */
    public final boolean allows(int row, int query, int key, int queries, int keys) {
        if (queries <= 0 || keys <= 0 || row < 0 || query < 0 || query >= queries || key < 0 || key >= keys) {
            throw new IndexOutOfBoundsException("row " + row + ", query " + query + " of " + queries + ", key " + key
                                                + " of " + keys);
        }
        checkSizes(queries, keys);
        if (ownRows() > 0 && row >= ownRows()) {
            throw new IndexOutOfBoundsException("row " + row + " of a mask made for " + ownRows() + " rows");
        }
        return answer(row, query, key, queries, keys);
    }

    /** The answer to {@link #allows}, for places already checked. Each kind of mask writes its own. */
    protected abstract boolean answer(int row, int query, int key, int queries, int keys);

    /**
     * For how many rows of a batch this mask has answers of its own; 0 when every row gets the same answers, so
     * that the mask fits a batch of any size and one array of flags serves all rows.
     */
    protected abstract int ownRows();

    /** Refuses a number of queries and keys this mask was not made for. A mask that fits any has nothing to check. */
    protected void checkSizes(int queries, int keys) {
    }

    /**
     * The answers for a whole batch as new arrays: one array for every row of the batch (length 1), or one per row.
     * Each array is (queries x keys), row after row: {@code flags[query * keys + key]} is true where the query may
     * look. Every query must be allowed to look at one key at least: attention turns the allowed scores into shares
     * that add up to 1, and shares of nothing would be 0 / 0.
     */
    public final boolean[][] rows(int batch, int queries, int keys) {
        if (batch <= 0 || queries <= 0 || keys <= 0) {
            throw new IllegalArgumentException("a mask needs at least one row, one query and one key");
        }
        checkSizes(queries, keys);
        if (ownRows() > 0 && ownRows() != batch) {
            throw new IllegalArgumentException("the mask has flags for " + ownRows() + " rows, but the batch has "
                                               + batch);
        }
        boolean[][] flags = new boolean[ownRows() == 0 ? 1 : batch][queries * keys];
        for (int row = 0; row < flags.length; row++) {
            for (int query = 0; query < queries; query++) {
                boolean any = false;
                for (int key = 0; key < keys; key++) {
                    boolean allowed = answer(row, query, key, queries, keys);  // checked once, above
                    flags[row][query * keys + key] = allowed;
                    any |= allowed;
                }
                if (!any) {
                    throw new IllegalArgumentException("every token must be allowed to look at one token at least, "
                                                       + "itself for example");
                }
            }
        }
        return flags;
    }
}
