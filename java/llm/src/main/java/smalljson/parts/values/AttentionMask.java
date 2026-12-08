package smalljson.parts.values;

/**
 * What each token may look at in attention. A mask answers one question: may the token at place {@code query}
 * look at the token at place {@code key}? There are two kinds:
 *
 * <ul>
 *   <li>{@link CausalMask}: a token sees itself and every token before it, never ahead. Training uses it.</li>
 *   <li>{@link PaddedMask}: flags worked out for each row of a batch, for prompts of different lengths.</li>
 * </ul>
 *
 * Attention does not know which kind it has. It calls {@link #rows} once and gets the flags as plain arrays, so the
 * loop over every score reads an array and calls no method.
 */
public abstract class AttentionMask {
    /**
     * The flags for a batch: one array for every row of the batch (length 1), or one per row. Each array is
     * (queries x keys), row after row: {@code flags[query * keys + key]} is true where the query may look.
     * {@code keys} can be more than {@code queries}: when writing an answer, the new tokens also look at the
     * earlier ones, whose keys are kept in the cache.
     */
    protected abstract boolean[][] flags(int batch, int queries, int keys);

    /**
     * The checked flags for a batch, as {@link #flags} describes them. Every query must be allowed to look at one
     * key at least: attention turns the allowed scores into shares that add up to 1, and shares of nothing would be
     * 0 / 0.
     */
    public final boolean[][] rows(int batch, int queries, int keys) {
        boolean[][] flags = flags(batch, queries, keys);
        if (flags.length != 1 && flags.length != batch) {
            throw new IllegalArgumentException("the mask must be one for every row, or one per row of the batch");
        }
        for (boolean[] one : flags) {
            if (one.length != queries * keys) {
                throw new IllegalArgumentException("the mask must be (new tokens x all tokens)");
            }
            for (int query = 0; query < queries; query++) {
                boolean any = false;
                for (int key = 0; key < keys; key++) {
                    any |= one[query * keys + key];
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
