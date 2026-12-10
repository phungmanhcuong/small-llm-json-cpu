package smalljson.parts.training;

import java.util.Arrays;
import java.util.List;

import smalljson.parts.values.TokenIds;

/**
 * One training batch, padded on the right: token numbers; labels (the answer's tokens, and NOT_SCORED for the prompt
 * and the padding); and real (true where a token is not padding: the prompt too, while the labels score only the
 * answer).
 */
public record Batch(TokenIds ids, int[][] labels, boolean[][] real) {
    /** The label of a token the loss ignores (the prompt and the padding). */
    public static final int NOT_SCORED = -100;

    /** How many tokens are not padding. */
    public int tokens() {
        int count = 0;
        for (boolean[] row : real) {
            for (boolean flag : row) {
                count += flag ? 1 : 0;
            }
        }
        return count;
    }

    /**
     * Token rows (each a prompt, then its answer) as one batch, padded on the right with padId. A row's labels are its
     * tokens from answerStart on, and NOT_SCORED before (the prompt) and after its end (the padding). The padding is
     * the end token, which also appears inside real text: so the labels and real are built from each row's length,
     * never from "ids != pad", which would also hide the answer's own end token. Training.loss then checks the guess at
     * place t against the label at t + 1: the guess at the prompt's last place against the answer's first token.
     */
    public static Batch pad(List<int[]> rows, List<Integer> answerStarts, int padId) {
        int width = 0;
        for (int[] row : rows) {
            width = Math.max(width, row.length);
        }
        int[][] ids = new int[rows.size()][width];
        int[][] labels = new int[rows.size()][width];
        boolean[][] real = new boolean[rows.size()][width];
        for (int row = 0; row < rows.size(); row++) {
            int[] tokens = rows.get(row);
            Arrays.fill(ids[row], padId);
            Arrays.fill(labels[row], NOT_SCORED);
            System.arraycopy(tokens, 0, ids[row], 0, tokens.length);
            for (int t = answerStarts.get(row); t < tokens.length; t++) {
                labels[row][t] = tokens[t];
            }
            Arrays.fill(real[row], 0, tokens.length, true);
        }
        return new Batch(new TokenIds(ids), labels, real);
    }
}
