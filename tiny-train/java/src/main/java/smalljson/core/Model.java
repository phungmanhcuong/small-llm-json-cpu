package smalljson.core;

import smalljson.math.Tensor;
import smalljson.parts.model.Backbone;
import smalljson.parts.model.Block;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.values.Angles;
import smalljson.parts.values.AttentionMask;
import smalljson.parts.values.CausalMask;
import smalljson.parts.values.Positions;
import smalljson.parts.values.TokenIds;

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
 * </pre>
 *
 * <p>Writing an answer (take the best-scoring token, add it, run again) is in the full version: java/, Model.write.
 *
 * <p>The weights live in parts.model (LanguageModel, Backbone, Block); this page is what the model does with them.
 * The sizes in the comments (30 layers, 576 numbers, 49,152 tokens) are SmolLM2-135M's; the code reads them from the
 * model. The tiny model has 4 layers and 96 numbers per token, with the same 49,152 tokens.
 */
public final class Model {
    private Model() {
    }

    /**
     * The model's numbers for every token: ids (rows, length) give (rows, length, 576). positions: where each
     * token stands in its text. mask: what each token may look at.
     */
    public static Tensor hiddenStates(LanguageModel model, TokenIds ids, Positions positions, AttentionMask mask) {
        Backbone body = model.backbone();
        Tensor x = body.embedTokens().forward(ids);  // each token: its row of 576 numbers
        Angles angles = body.rotary().forward(positions);  // where each token stands, as angles for attention
        for (int layer = 0; layer < body.layers().size(); layer++) {  // every layer once, in order
            x = block(body.layers().get(layer), x, angles, mask);
        }
        return body.norm().forward(x);
    }

    /**
     * The same for whole rows from the start, as in training: the tokens stand at positions 0, 1, 2, ..., and each
     * token looks at itself and the tokens before it, never ahead (a {@link CausalMask}). That is what lets the model
     * learn to guess the next token.
     */
    public static Tensor hiddenStates(LanguageModel model, TokenIds ids) {
        return hiddenStates(model, ids, Positions.counting(ids.rows(), ids.width(), 0), new CausalMask());
    }

    /**
     * One layer. Each half adds its result to the running numbers (a "residual" connection): first attention, which
     * mixes in what the earlier tokens hold; then the feed-forward part, which works on each token alone.
     */
    public static Tensor block(Block layer, Tensor x, Angles angles, AttentionMask mask) {
        Tensor y = x.add(layer.selfAttn().forward(layer.inputLayernorm().forward(x), angles, mask));
        return y.add(layer.mlp().forward(layer.postAttentionLayernorm().forward(y)));
    }

    /**
     * A score ("logit") for each of the 49,152 tokens that could come next. hidden: (..., 576), for all places or only
     * some: training gives only the places it checks. With tied weights the output layer
     * is the embedding table: a token's score is how well the numbers match that token's row.
     */
    public static Tensor scores(LanguageModel model, Tensor hidden) {
        return model.lmHead().forward(hidden);
    }
}
