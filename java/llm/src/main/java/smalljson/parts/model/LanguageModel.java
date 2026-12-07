package smalljson.parts.model;

import java.util.ArrayList;
import java.util.List;

import smalljson.math.Tensor;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;

/**
 * The whole model: token numbers in, a score for every possible next token out (Python:
 * architectures/common/language_model.py). Two ways in; the core page writes answers with it:
 *
 * <pre>
 *   forward(ids)        scores ("logits") for the next token at every position of whole texts
 *   hiddenStates(ids)   the last layer's numbers for every token; training uses it and scores only the answer
 *   Core.write(...)     writes answers token by token with a key/value cache; it calls hiddenStates too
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

    /**
     * Replaces the backbone (the looped kind wraps the dense one); the name "model" keeps its place. The new
     * backbone must keep the same embedding table, so that the tied output layer stays tied to it.
     */
    public void setBackbone(Backbone replacement) {
        model = part("model", replacement);
    }

    public Linear lmHead() {
        return lmHead;
    }

    /**
     * The last layer's numbers for every token: (batch, length, 576). Without positions, every row counts as
     * unpadded and starts after the tokens already in the cache; left-padded rows (writing) must give theirs.
     */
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

    /**
     * The weights that training moves: every weight (topLayers 0), or only the top topLayers layers (with all they
     * hold) and the final norm. With topLayers above 0 everything else stays frozen: the embedding table, the output
     * layer (tied or not) and the lower layers. For the dense kind only: TrainingSettings.check refuses train_layers
     * for the others, whose new parts would stay frozen: the loop gates, and the MoE routers of the lower layers.
     */
    public List<Parameter> weightsToTrain(int topLayers) {
        int count = model.layers().size();
        if (topLayers < 0 || topLayers > count) {
            throw new IllegalArgumentException("train_layers must be from 0 (every weight) to " + count);
        }
        for (Parameter weight : parameters()) {
            weight.setRequiresGrad(topLayers == 0);
        }
        if (topLayers > 0) {
            List<Module> parts = new ArrayList<>();
            for (int i = count - topLayers; i < count; i++) {
                parts.add(model.layers().get(i));
            }
            parts.add(model.norm());
            for (Module part : parts) {
                for (Parameter weight : part.parameters()) {
                    weight.setRequiresGrad(true);
                }
            }
        }
        List<Parameter> trainable = new ArrayList<>();
        for (Parameter weight : parameters()) {
            if (weight.requiresGrad()) {
                trainable.add(weight);
            }
        }
        return trainable;
    }
}
