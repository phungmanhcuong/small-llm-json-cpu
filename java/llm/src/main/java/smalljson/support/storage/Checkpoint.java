package smalljson.support.storage;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import smalljson.math.Tensor;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.kinds.ModelKinds;
import smalljson.parts.kinds.dense.Dense;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.text.Json;

/**
 * One model folder, of any kind (Python: support/checkpoint.py). It reads folders saved by smalljson 0.2 and later
 * (Python or Java), by smalljson 0.1 (the v0.1.0 release models) and by Hugging Face. A model folder holds:
 *
 * <pre>
 *   config.json        the sizes (Hugging Face's format)
 *   model.safetensors  the weights; a weight shared by two parts is stored once
 *   tokenizer.json     the tokenizer
 *   arch.json          the kind, for example {"arch": "moe", "experts": 4, "topk": 2, "every": 2}
 * </pre>
 * A folder without arch.json is a dense model, such as the downloaded base model.
 */
public final class Checkpoint {
    private final Path folder;

    public Checkpoint(Path folder) {
        this.folder = folder;
    }

    public Path folder() {
        return folder;
    }

    /** A loaded model and its kind. */
    public record Loaded(LanguageModel model, ModelKind kind) {
    }

    @SuppressWarnings("unchecked")
    public ModelKind kind() {
        Path path = folder.resolve("arch.json");
        if (!Files.exists(path)) {
            return new Dense();
        }
        try {
            return ModelKinds.fromMap((Map<String, Object>) Json.parse(Files.readString(path, StandardCharsets.UTF_8)));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The model's tokenizer, splitting digits as its tokenizer.json says. */
    public ByteLevelBpeTokenizer tokenizer() {
        return tokenizer(null);
    }

    /** splitDigits null follows tokenizer.json; false copies the transformers library (see fromSpec). */
    public ByteLevelBpeTokenizer tokenizer(Boolean splitDigits) {
        return readTokenizer(folder.resolve("tokenizer.json"), splitDigits);
    }

    /** A tokenizer from a Hugging Face tokenizer.json file; splitDigits as in ByteLevelBpeTokenizer.fromSpec. */
    @SuppressWarnings("unchecked")
    public static ByteLevelBpeTokenizer readTokenizer(Path path, Boolean splitDigits) {
        return ByteLevelBpeTokenizer.fromSpec((Map<String, Object>) readJson(path), splitDigits, path.toString());
    }

    /** The model's sizes from a Hugging Face config.json file. */
    @SuppressWarnings("unchecked")
    public static ModelConfig readConfig(Path path) {
        return ModelConfig.fromMap((Map<String, Object>) readJson(path), path.toString());
    }

    private static Object readJson(Path path) {
        try {
            return Json.parse(Files.readString(path, StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Returns the model (32-bit numbers, in test mode) and its kind. */
    public Loaded load() {
        ModelConfig config = readConfig(folder.resolve("config.json"));
        ModelKind kind = kind();
        LanguageModel model;
        try (var zeros = Init.noRandomWeights()) {  // every weight is read from the file below
            model = new LanguageModel(config);
            kind.apply(model);
        }
        Map<String, Tensor> weights = new LinkedHashMap<>();
        for (Map.Entry<String, StoredTensor> stored : upgrade(new SafetensorsFile(folder.resolve("model.safetensors"))
                .read()).entrySet()) {
            StoredTensor tensor = stored.getValue();
            weights.put(stored.getKey(), new Tensor(tensor.toFloats(), tensor.shape()));
        }
        Module.LoadResult result = model.loadStateDict(weights);
        // A tied table is stored under one of its two names: SmolLM2 keeps model.embed_tokens.weight, other savers
        // keep lm_head.weight. Either is fine, as long as the other one is the only name missing: in the model both
        // names point at the same weight table, so loading one fills both.
        Set<String> missing = new TreeSet<>(result.missing());
        Set<String> names = Set.of("lm_head.weight", "model.embed_tokens.weight");
        if (config.tieWordEmbeddings() && missing.stream().filter(names::contains).count() == 1) {
            missing.removeAll(names);
        }
        if (!missing.isEmpty() || !result.unexpected().isEmpty()) {
            throw new IllegalArgumentException(folder + ": the weights do not fit a " + kind.name() + " model (missing "
                + first3(List.copyOf(missing)) + ", unexpected " + first3(result.unexpected()) + ")");
        }
        model.eval();
        return new Loaded(model, kind);
    }

    private static List<String> first3(List<String> names) {
        return names.subList(0, Math.min(3, names.size()));
    }

    /**
     * half=true stores 16-bit weights (bfloat16), which halves the file: the release models are stored this way.
     * tokenizerFile is copied into the folder, unless it is null or already there.
     */
    public void save(LanguageModel model, ModelKind kind, Path tokenizerFile, boolean half) {
        try {
            Files.createDirectories(folder);
            Files.writeString(folder.resolve("config.json"), Json.indent(model.config().toMap(), 1) + "\n",
                              StandardCharsets.UTF_8);
            boolean tied = model.config().tieWordEmbeddings();
            Map<String, StoredTensor> weights = new LinkedHashMap<>();
            for (Map.Entry<String, Parameter> weight : model.stateDict().entrySet()) {
                if (!(tied && weight.getKey().equals("lm_head.weight"))) {  // the tied output layer is the embedding table
                    weights.put(weight.getKey(), StoredTensor.ofFloats(weight.getValue().shape().sizes(), weight.getValue().data()));
                }
            }
            new SafetensorsFile(folder.resolve("model.safetensors")).write(weights, null, half);
            Path target = folder.resolve("tokenizer.json");
            if (tokenizerFile != null && !(Files.exists(target) && Files.isSameFile(tokenizerFile, target))) {
                Files.copy(tokenizerFile, target, StandardCopyOption.REPLACE_EXISTING);
            }
            Files.writeString(folder.resolve("arch.json"), Json.indent(kind.toMap(), 1) + "\n", StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Weight names from smalljson 0.1. Its looped model wrapped every layer ("model.layers.3.layer.mlp...") and kept
     * its 15 gates as layers 30 to 44 ("model.layers.30.gate").
     */
    static Map<String, StoredTensor> upgrade(Map<String, StoredTensor> weights) {
        if (weights.keySet().stream().noneMatch(name -> name.contains(".layer."))) {
            return weights;
        }
        int firstExtra = 1 + weights.keySet().stream().filter(name -> name.contains(".layer."))
            .mapToInt(name -> Integer.parseInt(name.split("\\.")[2])).max().getAsInt();
        Map<String, StoredTensor> renamed = new LinkedHashMap<>();
        for (Map.Entry<String, StoredTensor> weight : weights.entrySet()) {
            String[] parts = weight.getKey().split("\\.", -1);
            if (parts.length == 4 && parts[0].equals("model") && parts[1].equals("layers") && parts[3].equals("gate")) {
                renamed.put("model.extra_passes." + (Integer.parseInt(parts[2]) - firstExtra) + ".gate", weight.getValue());
            } else {
                renamed.put(weight.getKey().replaceFirst("\\.layer\\.", "."), weight.getValue());
            }
        }
        return renamed;
    }
}
