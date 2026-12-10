package smalljson.parts.model;

import java.util.ArrayList;
import java.util.List;

import smalljson.parts.layers.Embedding;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.ModuleList;

/**
 * Token embeddings, the layers in order, and a final norm. Hugging Face calls this part "model" (Python:
 * parts/model/backbone.py). It holds the weights; the model page (core.Model) runs them.
 *
 * <p>It is made from its four parts. {@link #build} makes new ones with random weights.
 */
public final class Backbone extends Module {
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
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            blocks.add(new Block(config));
        }
        return new Backbone(new Embedding(config.vocabSize(), config.hiddenSize()), new ModuleList<>(blocks),
                            new RMSNorm(config.hiddenSize(), config.rmsNormEps().doubleValue()),
                            new RotaryEmbedding(config.headDim(), config.ropeTheta().doubleValue()));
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
}
