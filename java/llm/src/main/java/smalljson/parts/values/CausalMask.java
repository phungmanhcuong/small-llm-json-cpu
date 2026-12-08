package smalljson.parts.values;

/**
 * Each token sees itself and every token before it, never ahead. That is what lets the model learn to guess the
 * next token: it cannot peek. The same for every row of a batch, so it needs no data of its own.
 */
public final class CausalMask extends AttentionMask {
    /** Whether the query at place {@code query} of {@code queries} new tokens may look at {@code key}. */
    public static boolean allows(int query, int key, int queries, int keys) {
        return key <= query + keys - queries;  // the new tokens are the last of all the tokens
    }

    @Override
    protected boolean[][] flags(int batch, int queries, int keys) {
        boolean[] flags = new boolean[queries * keys];
        for (int query = 0; query < queries; query++) {
            for (int key = 0; key < keys; key++) {
                flags[query * keys + key] = allows(query, key, queries, keys);
            }
        }
        return new boolean[][] {flags};
    }

    @Override
    public String toString() {
        return "CausalMask";
    }
}
