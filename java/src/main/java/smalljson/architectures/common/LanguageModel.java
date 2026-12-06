package smalljson.architectures.common;

import java.util.ArrayList;
import java.util.List;

import smalljson.engine.Linear;
import smalljson.engine.Module;
import smalljson.engine.Tensor;

/**
 * The whole model: token numbers in, a score for every possible next token out; and writing answers with it (Python:
 * architectures/common/language_model.py). Three ways in:
 *
 * <pre>
 *   forward(ids)        scores ("logits") for the next token at every position of whole texts
 *   hiddenStates(ids)   the last layer's numbers for every token; training uses it and scores only the answer
 *   generate(prompts)   writes answers token by token with a key/value cache; it calls hiddenStates too
 * </pre>
 *
 * The output layer (lm_head) gives a score to each of the 49,152 tokens. With tied weights it reuses the embedding
 * table: a token's score is how well the last layer's numbers match that token's row.
 */
public final class LanguageModel extends Module {
    private final ModelConfig config;
    private Backbone model;
    private final Linear lmHead;

    public LanguageModel(ModelConfig config) {
        this.config = config;
        model = part("model", Backbone.build(config));  // "model": Hugging Face's weight names start "model."
        lmHead = part("lm_head", new Linear(config.hiddenSize, config.vocabSize,
                                            config.tieWordEmbeddings ? model.embedTokens().weight() : null));
    }

    public ModelConfig config() {
        return config;
    }

    public Backbone backbone() {
        return model;
    }

    /** Replaces the backbone (the looped kind wraps the dense one); the name "model" keeps its place. */
    public void setBackbone(Backbone replacement) {
        model = part("model", replacement);
    }

    public Linear lmHead() {
        return lmHead;
    }

    /** The last layer's numbers for every token: (batch, length, 576). Positions follow the cache when not given. */
    public Tensor hiddenStates(int[][] ids, int[][] positions, boolean[][] mask, KVCache cache) {
        if (positions == null) {  // after the tokens already in the cache, if any
            int start = cache != null ? cache.length() : 0;
            positions = new int[ids.length][ids[0].length];
            for (int b = 0; b < ids.length; b++) {
                for (int t = 0; t < ids[0].length; t++) {
                    positions[b][t] = start + t;
                }
            }
        }
        return model.forward(ids, positions, mask, cache);
    }

    public Tensor hiddenStates(int[][] ids) {
        return hiddenStates(ids, null, null, null);
    }

    public Tensor forward(int[][] ids) {
        return lmHead.forward(hiddenStates(ids));
    }

    /** The last position of every row: x[:, -1] in NumPy, for x of shape (batch, length, width). */
    static Tensor lastPosition(Tensor x) {
        int batch = x.dim(0);
        int length = x.dim(1);
        int[] rows = new int[batch];
        for (int b = 0; b < batch; b++) {
            rows[b] = b * length + length - 1;
        }
        return x.reshape(batch * length, x.dim(2)).rows(rows);
    }

    /**
     * Greedy writing: at each step take the token with the highest score. Works on a batch of prompts at once.
     * Returns the new tokens of each prompt, up to and including endId, and nothing after it.
     */
    public List<List<Integer>> generate(List<int[]> prompts, int endId, int padId, int maxNewTokens) {
        try (var off = Tensor.noGrad()) {  // writing needs no gradients
            LeftPaddedBatch batch = new LeftPaddedBatch(prompts, padId);
            KVCache cache = new KVCache();
            List<List<Integer>> written = new ArrayList<>();
            for (int i = 0; i < prompts.size(); i++) {
                written.add(new ArrayList<>());
            }
            boolean[] done = new boolean[prompts.size()];
            // The output layer runs only on the last position: 49,152 scores for that one, none for the prompt.
            Tensor last = lastPosition(hiddenStates(batch.ids, batch.positions, batch.firstMask(), cache));
            for (int step = 0; step < maxNewTokens; step++) {  // rows that are done keep stepping (the batch stays
                int[] next = argmax(lmHead.forward(last));  // one block); their extra tokens are never kept
                boolean allDone = true;
                for (int row = 0; row < done.length; row++) {
                    if (!done[row]) {
                        written.get(row).add(next[row]);
                    }
                    done[row] |= next[row] == endId;
                    allDone &= done[row];
                }
                if (allDone || step == maxNewTokens - 1) {
                    break;
                }
                boolean[][] mask = batch.nextStep();
                int[][] nextIds = new int[next.length][];
                for (int row = 0; row < next.length; row++) {
                    nextIds[row] = new int[] {next[row]};
                }
                last = lastPosition(hiddenStates(nextIds, batch.positions, mask, cache));
            }
            return written;
        }
    }

    /** For each row of scores, the place of the highest one (the first, on a tie; a NaN wins, as in NumPy). */
    static int[] argmax(Tensor scores) {
        int width = scores.dim(-1);
        int rows = scores.size() / width;
        int[] best = new int[rows];
        for (int r = 0; r < rows; r++) {
            int at = 0;
            for (int c = 1; c < width && !Float.isNaN(scores.data[r * width + at]); c++) {
                float value = scores.data[r * width + c];
                if (value > scores.data[r * width + at] || Float.isNaN(value)) {
                    at = c;
                }
            }
            best[r] = at;
        }
        return best;
    }
}
