package smalljson.parts.values;

/**
 * Each token sees itself and every token before it, never ahead. That is what lets the model learn to guess the
 * next token: it cannot peek. The same for every row of a batch, so it needs no data of its own, and any two
 * causal masks are equal.
 */
public final class CausalMask extends AttentionMask {
    @Override
    protected boolean answer(int row, int query, int key, int queries, int keys) {
        return key <= query + keys - queries;  // the queries are the last of the keys
    }

    @Override
    protected int ownRows() {
        return 0;  // the same for every row
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof CausalMask;
    }

    @Override
    public int hashCode() {
        return CausalMask.class.hashCode();
    }

    @Override
    public String toString() {
        return "CausalMask";
    }
}
