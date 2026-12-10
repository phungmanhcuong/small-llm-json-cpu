package smalljson.parts.values;

/**
 * The token numbers of a batch: one row per text, one whole number per token, each row as long as the others
 * (shorter texts are padded). The tokenizer turns text into these numbers; the embedding turns each into its row
 * of 576 numbers.
 */
public final class TokenIds extends IntGrid {
    public TokenIds(int[][] rows) {
        super("token numbers", rows);
    }
}
