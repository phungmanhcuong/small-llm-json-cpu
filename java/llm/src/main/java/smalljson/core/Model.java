package smalljson.core;

import java.util.ArrayList;
import java.util.List;

import smalljson.math.Tensor;
import smalljson.parts.model.Backbone;
import smalljson.parts.model.Block;
import smalljson.parts.model.KVCache;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.LayerStep;
import smalljson.parts.model.LeftPaddedBatch;

/**
 * How a language model computes, on one page. Read this first; {@link Training} shows how it learns.
 *
 * <pre>
 * token numbers                        one whole number per token (parts.tokenizer)
 *   -> embedding                       each token's row of 576 numbers        parts.layers.Embedding
 *   -> the layers, one after another   30 in SmolLM2-135M; each is a block:   block() below
 *         x = x + attention(norm(x))       a token takes in what the tokens     parts.model.Attention
 *                                          before it hold (rotary positions
 *                                          say where each token stands)
 *         x = x + feed-forward(norm(x))    then each token is worked on alone   parts.model.FeedForward
 *   -> a final norm                    the "hidden states": 576 numbers per token
 *   -> the output layer                a score for each of the 49,152 tokens that could come next   scores()
 * writing                              take the best-scoring token, add it, run again                write()
 * </pre>
 *
 * <p>The weights live in parts.model (LanguageModel, Backbone, Block); this page is what the model does with them.
 * The three kinds change little here: looped runs its top layers a second time (more steps, each with a gate), and
 * MoE puts its experts in the place of some feed-forward parts (parts.kinds). The sizes (30 layers, 576 numbers,
 * 49,152 tokens) are SmolLM2-135M's; the code reads them from the model.
 */
public final class Model {
    private Model() {
    }

    /**
     * The model's numbers for every token: ids (rows, length) give (rows, length, 576).
     *
     * <p>Without positions, the tokens of each row stand at 0, 1, 2, ... (after the tokens already in the cache).
     * Without a mask, each token looks at itself and the tokens before it, never ahead: that is what lets the model
     * learn to guess the next token. Writing gives its own positions and mask (left-padded prompts).
     */
    public static Tensor hiddenStates(LanguageModel model, int[][] ids, int[][] positions, boolean[][] mask,
                                      KVCache cache) {
        if (positions == null) {
            int start = cache != null ? cache.length() : 0;
            positions = new int[ids.length][ids[0].length];
            for (int row = 0; row < ids.length; row++) {
                for (int t = 0; t < ids[0].length; t++) {
                    positions[row][t] = start + t;
                }
            }
        }
        Backbone body = model.backbone();
        Tensor x = body.embedTokens().forward(ids);  // each token: its row of 576 numbers
        float[][] angles = body.rotary().forward(positions);  // where each token stands, as angles for attention
        for (LayerStep step : body.steps()) {  // every layer once (looped: then the top layers again, gated)
            KVCache.Entry entry = cache == null ? null : cache.entry(step.cacheEntry());
            x = step.gated(x, block(body.layers().get(step.layer()), x, angles[0], angles[1], mask, entry));
        }
        return body.norm().forward(x);
    }

    /** The same for whole rows from the start, as in training: no cache, each token looks back only. */
    public static Tensor hiddenStates(LanguageModel model, int[][] ids) {
        return hiddenStates(model, ids, null, null, null);
    }

    /**
     * One layer. Each half adds its result to the running numbers (a "residual" connection): first attention, which
     * mixes in what the earlier tokens hold; then the feed-forward part, which works on each token alone.
     */
    public static Tensor block(Block layer, Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache.Entry cache) {
        Tensor y = x.add(layer.selfAttn().forward(layer.inputLayernorm().forward(x), cos, sin, mask, cache));
        return y.add(layer.mlp().forward(layer.postAttentionLayernorm().forward(y)));
    }

    /**
     * A score ("logit") for each of the 49,152 tokens that could come next. hidden: (..., 576), for all places or only
     * some: training gives only the places it checks, writing only the last place. With tied weights the output layer
     * is the embedding table: a token's score is how well the numbers match that token's row.
     */
    public static Tensor scores(LanguageModel model, Tensor hidden) {
        return model.lmHead().forward(hidden);
    }

    /**
     * Greedy writing: at each step take the token with the highest score, add it, and run again; for a batch of
     * prompts at once. The model reads the prompts once and keeps what each layer worked out for them (attention's
     * keys and values) in a cache; after that it reads only each new token. Returns each prompt's new tokens, up to
     * and including endId.
     */
    public static List<List<Integer>> write(LanguageModel model, List<int[]> prompts, int endId, int padId,
                                            int maxNewTokens) {
        model.eval();  // test mode
        try (var off = Tensor.noGrad()) {  // writing needs no gradients
            // Short prompts are padded on the left, so every row's newest token is in the last column (lastPlace).
            LeftPaddedBatch batch = new LeftPaddedBatch(prompts, padId);
            KVCache cache = new KVCache();
            List<List<Integer>> written = new ArrayList<>();
            for (int i = 0; i < prompts.size(); i++) {
                written.add(new ArrayList<>());
            }
            boolean[] done = new boolean[prompts.size()];
            // First the whole prompt, once; the cache keeps what attention worked out for it. The output layer
            // runs only on the last place: 49,152 scores for that one, none for the prompt.
            Tensor last = lastPlace(hiddenStates(model, batch.ids, batch.positions, batch.firstMask(), cache));
            for (int step = 0; step < maxNewTokens; step++) {  // rows that are done keep stepping (the batch stays
                int[] next = scores(model, last).argmax();  // one block); their extra tokens are never kept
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
                boolean[][] mask = batch.nextStep();  // then only the new token of each row
                int[][] nextIds = new int[next.length][];
                for (int row = 0; row < next.length; row++) {
                    nextIds[row] = new int[] {next[row]};
                }
                last = lastPlace(hiddenStates(model, nextIds, batch.positions, mask, cache));
            }
            return written;
        }
    }

    /** The last place of every row: x[:, -1] in NumPy, for x of shape (batch, length, width). */
    private static Tensor lastPlace(Tensor x) {
        int batchSize = x.dim(0);
        int length = x.dim(1);
        int[] rows = new int[batchSize];
        for (int b = 0; b < batchSize; b++) {
            rows[b] = b * length + length - 1;
        }
        return x.reshape(batchSize * length, x.dim(2)).rows(rows);
    }
}
