package smalljson.parts.values;

/**
 * What each token may look at in attention. A mask answers one question ({@link #allows}): in this row of the
 * batch, may the token at place {@code query} look at the token at place {@code key}? There are two kinds:
 *
 * <ul>
 *   <li>{@link CausalMask}: a token sees itself and every token before it, never ahead. Training uses it.</li>
 *   <li>{@link PaddedMask}: flags worked out for each row of a batch, for prompts of different lengths.</li>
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
    public abstract boolean allows(int row, int query, int key, int queries, int keys);

    /** Whether every row of a batch gets the same answers, so that one array of flags serves them all. */
    protected abstract boolean sameForEveryRow();

    /** Refuses a batch this mask does not fit. A mask that fits any batch has nothing to check. */
    protected void checkFits(int batch, int queries, int keys) {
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
        checkFits(batch, queries, keys);
        boolean[][] flags = new boolean[sameForEveryRow() ? 1 : batch][queries * keys];
        for (int row = 0; row < flags.length; row++) {
            for (int query = 0; query < queries; query++) {
                boolean any = false;
                for (int key = 0; key < keys; key++) {
                    boolean allowed = allows(row, query, key, queries, keys);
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
