package smalljson.architectures.common;

import java.util.ArrayList;
import java.util.List;

import smalljson.architectures.common.Blocks.Block;
import smalljson.architectures.common.Blocks.RMSNorm;
import smalljson.architectures.common.Blocks.RotaryEmbedding;
import smalljson.engine.Embedding;
import smalljson.engine.Module;
import smalljson.engine.ModuleList;
import smalljson.engine.Tensor;

/**
 * Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model" (Python:
 * architectures/common/backbone.py).
 *
 * <p>It is made from its four parts. {@link #build} makes new ones with random weights; the looped kind makes a
 * backbone from the parts of a trained one instead.
 */
public class Backbone extends Module {
    private final Embedding embedTokens;
    private final ModuleList<Block> layers;
    private final RMSNorm norm;
    private final RotaryEmbedding rotary;

    public Backbone(Embedding embedTokens, ModuleList<Block> layers, RMSNorm norm, RotaryEmbedding rotary) {
        this.embedTokens = part("embed_tokens", embedTokens);
        this.layers = part("layers", layers);
        this.norm = part("norm", norm);
        this.rotary = part("rotary", rotary);
    }

    /** A new backbone of the config's sizes, with random weights (loading a model fills them in later). */
    public static Backbone build(ModelConfig config) {
        List<Block> blocks = new ArrayList<>();
        for (int i = 0; i < config.numHiddenLayers; i++) {
            blocks.add(new Block(config));
        }
        return new Backbone(new Embedding(config.vocabSize, config.hiddenSize), new ModuleList<>(blocks),
                            new RMSNorm(config.hiddenSize, config.rmsNormEps.doubleValue()),
                            new RotaryEmbedding(config.headDim, config.ropeTheta.doubleValue()));
    }

    public Embedding embedTokens() {
        return embedTokens;
    }

    public ModuleList<Block> layers() {
        return layers;
    }

    public RMSNorm norm() {
        return norm;
    }

    public RotaryEmbedding rotary() {
        return rotary;
    }

    /** ids and positions: (batch, length) whole numbers. Returns the last layer's numbers, normed. */
    public Tensor forward(int[][] ids, int[][] positions, boolean[][] mask, KVCache cache) {
        int batch = ids.length;
        int length = ids[0].length;
        int[] flat = new int[batch * length];
        for (int b = 0; b < batch; b++) {
            System.arraycopy(ids[b], 0, flat, b * length, length);
        }
        Tensor x = embedTokens.forward(flat, new int[] {batch, length});
        float[][] angles = rotary.forward(positions);
        x = runLayers(x, angles[0], angles[1], mask, cache);
        return norm.forward(x);
    }

    /**
     * Every layer once, in order; layer i keeps its keys and values in cache entry i. (The looped kind adds its extra
     * passes after these.)
     */
    protected Tensor runLayers(Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache cache) {
        for (int number = 0; number < layers.size(); number++) {
            x = layers.get(number).forward(x, cos, sin, mask, cache == null ? null : cache.entry(number));
        }
        return x;
    }
}
