package smalljson.parts.training;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;

/**
 * Batches for training (Python: Batcher in training.py), two jobs. Which examples go together: endless batches, each
 * pass over the data in a new order (a last batch that is not full is skipped); the order comes from Python's random
 * numbers, so with the same seed the batches are the Python version's batches. And padding: token rows of different
 * lengths become one table (the core page makes the rows: Core.encode).
 */
public final class Batcher implements Iterable<List<Example>> {
    /** The label of a token the loss ignores (the prompt and the padding). */
    public static final int NOT_SCORED = -100;

    /**
     * One batch, padded on the right: token numbers; labels (the answer's numbers, NOT_SCORED for the prompt and the
     * padding); and real (true where a token is not padding: the prompt too, while the labels score only the answer).
     */
    public record Batch(int[][] ids, int[][] labels, boolean[][] real) {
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
    }

    private final List<Example> examples;
    private final int size;
    private final PythonRandom rng;

    public Batcher(List<Example> examples, int size, PythonRandom rng) {
        if (size < 1 || examples.size() < size) {
            throw new IllegalArgumentException("a batch needs at least 1 example and at most " + examples.size()
                                               + " (got " + size + ")");
        }
        this.examples = examples;
        this.size = size;
        this.rng = rng;
    }

    @Override
    public Iterator<List<Example>> iterator() {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            order.add(i);
        }
        return new Iterator<>() {
            private int start = examples.size();  // a new order is drawn before the first batch

            @Override
            public boolean hasNext() {
                return true;
            }

            @Override
            public List<Example> next() {
                if (start + size > order.size()) {
                    rng.shuffle(order);
                    start = 0;
                }
                List<Example> picked = new ArrayList<>();
                for (int i = start; i < start + size; i++) {
                    picked.add(examples.get(order.get(i)));
                }
                start += size;
                return picked;
            }
        };
    }

    /**
     * Token rows (each a prompt, then its answer) as one batch, padded on the right with padId. A row's labels are its
     * tokens from answerStart on, and NOT_SCORED before (the prompt) and after its end (the padding). The padding is
     * the end token, which also appears inside real text: so the labels and real are built from each row's length,
     * never from "ids != pad", which would also hide the answer's own end token.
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
        return new Batch(ids, labels, real);
    }
}
