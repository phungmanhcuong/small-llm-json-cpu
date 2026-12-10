package smalljson.parts.model;

import java.util.ArrayList;
import java.util.List;

import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;

/**
 * The weights of the whole model: the backbone (embeddings, layers, final norm) and the output layer (Python:
 * parts/model/language_model.py). The model page, core.Model, has what the model does with them: hiddenStates
 * and scores.
 *
 * The output layer (lm_head) gives a score to each of the 49,152 tokens. With tied weights it reuses the embedding
 * table: a token's score is how well the last layer's numbers match that token's row.
 */
public final class LanguageModel extends Module {
    private final ModelConfig config;
    private final Backbone model;
    private final Linear lmHead;

    public LanguageModel(ModelConfig config) {
        this.config = config;
        model = part("model", Backbone.build(config));  // "model": Hugging Face's weight names start "model."
        lmHead = part("lm_head", new Linear(config.hiddenSize(), config.vocabSize(),
                                            config.tieWordEmbeddings() ? model.embedTokens().weight() : null));
    }

    public ModelConfig config() {
        return config;
    }

    public Backbone backbone() {
        return model;
    }

    public Linear lmHead() {
        return lmHead;
    }

    /** The weights that training moves: every weight, each once (the tied table has two names). */
    public List<Parameter> weightsToTrain() {
        for (Parameter weight : parameters()) {
            weight.setRequiresGrad(true);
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
