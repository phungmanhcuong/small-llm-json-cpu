package smalljson.support.cli;

import java.nio.file.Path;
import java.util.Map;

import smalljson.parts.kinds.dense.Dense;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.support.storage.Checkpoint;

/**
 * Makes a new model with random starting weights, to train it from scratch instead of fine-tuning SmolLM2 (as
 * new_model.py). Every weight table starts at random with spread 0.02, as in Llama-style models; the norms start at
 * 1. The tokenizer is SmolLM2's (the copy in tests/fixtures), so the answers are scored the same way.
 */
public final class NewModel {
    public static final String USAGE = String.join("\n",
        "new-model --out FOLDER [--size tiny|small|smollm] [--seed 0] [--tokenizer FILE]",
        "  tiny: 4 layers, 96 numbers per token (about 5 million weights); small: 6 layers, 256 (about 17 million);",
        "  smollm: SmolLM2-135M's own shape. Then: train --model FOLDER --data ... (training from scratch)");
    private static final double SPREAD = 0.02;
    private static final String TOKENIZER = "tests/fixtures/smollm2_tokenizer.json";

    private NewModel() {
    }

    /** A model of the given size with random starting weights (the same ones for the same seed). */
    public static LanguageModel newModel(String size, long seed) {
        Init.seed(seed);
        LanguageModel model = new LanguageModel(config(size));
        for (Map.Entry<String, Parameter> named : model.namedParameters()) {
            Parameter weight = named.getValue();
            if (weight.shape().sizes().length == 2) {  // the token table and every linear layer; the norms stay 1
                float[] start = Init.normal(weight.data().length, 0.0, SPREAD);
                System.arraycopy(start, 0, weight.data(), 0, start.length);
            }
        }
        return model;
    }

    static ModelConfig config(String size) {
        return switch (size) {
            case "tiny" -> ModelConfig.builder().hiddenSize(96).intermediateSize(256).numHiddenLayers(4)
                .numAttentionHeads(4).numKeyValueHeads(2).headDim(24).build();
            case "small" -> ModelConfig.builder().hiddenSize(256).intermediateSize(768).numHiddenLayers(6)
                .numAttentionHeads(4).numKeyValueHeads(2).headDim(64).build();
            case "smollm" -> ModelConfig.builder().build();  // the defaults are SmolLM2-135M's
            default -> throw new Arguments.UsageError("--size must be tiny, small or smollm");
        };
    }

    public static void run(String[] args) {
        Arguments options = new Arguments(args);
        String size = options.value("--size", "tiny");
        String out = options.value("--out", null);
        int seed = options.intValue("--seed", 0);
        String tokenizer = options.value("--tokenizer", TOKENIZER);
        options.positionals(0, 0);
        if (out == null) {
            throw new Arguments.UsageError("--out is needed: the new model folder");
        }
        LanguageModel model = newModel(size, seed);
        new Checkpoint(Path.of(out)).save(model, new Dense(), Path.of(tokenizer), false);
        System.out.printf("new %s model in %s: %,d weights, random start (seed %d)%n", size, out, model.countWeights(),
                          seed);
    }
}
