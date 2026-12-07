package smalljson.parts.training;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;

/**
 * Endless shuffled batches of examples as token numbers, with labels that score only the answer (Python: Batcher in
 * training.py). Each pass over the data uses a new order; a last batch that is not full is skipped. The order comes
 * from Python's random numbers, so with the same seed the batches are the Python version's batches.
 */
public final class Batcher implements Iterable<Batcher.Batch> {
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
    private final ByteLevelBpeTokenizer tokenizer;
    private final int size;
    private final PythonRandom rng;
    private final PromptFormat format = new PromptFormat();
    private final int padId;

    public Batcher(List<Example> examples, ByteLevelBpeTokenizer tokenizer, int size, PythonRandom rng) {
        if (size < 1 || examples.size() < size) {
            throw new IllegalArgumentException("a batch needs at least 1 example and at most " + examples.size()
                                               + " (got " + size + ")");
        }
        this.examples = examples;
        this.tokenizer = tokenizer;
        this.size = size;
        this.rng = rng;
        // The padding is the end token, which also appears inside real text. So `real` and the labels are built from
        // each row's length, never from "ids != pad", which would also hide the answer's own end token.
        this.padId = tokenizer.tokenId(PromptFormat.END);
    }

    @Override
    public Iterator<Batch> iterator() {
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
            public Batch next() {
                if (start + size > order.size()) {
                    rng.shuffle(order);
                    start = 0;
                }
                List<Example> picked = new ArrayList<>();
                for (int i = start; i < start + size; i++) {
                    picked.add(examples.get(order.get(i)));
                }
                start += size;
                return encode(picked);
            }
        };
    }

    /**
     * Token numbers of prompt + answer, padded on the right. The first end token after the answer is scored; the
     * padding after it is not. In the loss, the hidden state at each position predicts the label one to its right.
     */
    public Batch encode(List<Example> batch) {
        List<int[]> rowIds = new ArrayList<>();
        List<Integer> promptLengths = new ArrayList<>();
        int width = 0;
        for (Example example : batch) {
            List<Integer> prompt = tokenizer.encode(format.prompt(example.message()));
            List<Integer> answer = tokenizer.encode(format.target(example.answer()));
            int[] ids = new int[prompt.size() + answer.size()];
            for (int i = 0; i < prompt.size(); i++) {
                ids[i] = prompt.get(i);
            }
            for (int i = 0; i < answer.size(); i++) {
                ids[prompt.size() + i] = answer.get(i);
            }
            rowIds.add(ids);
            promptLengths.add(prompt.size());
            width = Math.max(width, ids.length);
        }
        int[][] ids = new int[batch.size()][width];
        int[][] labels = new int[batch.size()][width];
        boolean[][] real = new boolean[batch.size()][width];
        for (int row = 0; row < batch.size(); row++) {
            int[] tokens = rowIds.get(row);
            Arrays.fill(ids[row], padId);
            Arrays.fill(labels[row], NOT_SCORED);
            System.arraycopy(tokens, 0, ids[row], 0, tokens.length);
            for (int t = promptLengths.get(row); t < tokens.length; t++) {
                labels[row][t] = tokens[t];
            }
            Arrays.fill(real[row], 0, tokens.length, true);
        }
        return new Batch(ids, labels, real);
    }
}
