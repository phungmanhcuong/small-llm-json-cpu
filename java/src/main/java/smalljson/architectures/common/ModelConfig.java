package smalljson.architectures.common;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.util.Json;

/**
 * The model's sizes, and reading them from a Hugging Face config.json (Python: architectures/common/config.py). The
 * defaults are SmolLM2-135M's. Reading a config.json is different: like Hugging Face, {@link #fromFile} fills any
 * setting the file leaves out with Llama's own default.
 */
public final class ModelConfig {
    public int vocabSize = 49152;  // how many different tokens exist
    public int hiddenSize = 576;  // numbers per token between the layers
    public int intermediateSize = 1536;  // width inside the feed-forward part
    public int numHiddenLayers = 30;
    public int numAttentionHeads = 9;  // query heads
    public int numKeyValueHeads = 3;  // key/value heads; each one is shared by 3 query heads
    public int headDim = 64;  // numbers per head
    /** Kept as read (a whole number or a float), so that saving writes it as Python does. */
    public Number rmsNormEps = 1e-5;
    public Number ropeTheta = 100000.0;  // sets how fast the rotary angles turn
    public int maxPositionEmbeddings = 8192;
    public boolean tieWordEmbeddings = true;  // the output layer reuses the input embeddings

    /** What Hugging Face's LlamaConfig uses when a setting is missing from config.json. */
    private static final Map<String, Object> LLAMA_DEFAULTS = Map.of(
        "vocab_size", 32000L, "hidden_size", 4096L, "intermediate_size", 11008L, "num_hidden_layers", 32L,
        "num_attention_heads", 32L, "rms_norm_eps", 1e-6, "max_position_embeddings", 2048L,
        "tie_word_embeddings", false);

    /** Settings missing from the file get the defaults of Hugging Face's Llama, not SmolLM2's. */
    @SuppressWarnings("unchecked")
    public static ModelConfig fromFile(Path path) {
        Map<String, Object> values;
        try {
            values = (Map<String, Object>) Json.parse(Files.readString(path, StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        for (Map.Entry<String, Object> setting : LLAMA_DEFAULTS.entrySet()) {
            if (values.get(setting.getKey()) == null) {
                values.put(setting.getKey(), setting.getValue());
            }
        }
        Map<String, Object> rope = orEmpty(values.get("rope_parameters"));
        Map<String, Object> scaling = orEmpty(values.get("rope_scaling"));
        Object scalingType = firstSet(scaling.get("rope_type"), scaling.get("type"), "default");
        boolean unsupported = !(values.get("model_type") == null || "llama".equals(values.get("model_type")))
            || !"default".equals(scalingType)  // Qwen2, for one, has biases it never names
            || !"default".equals(firstSet(rope.get("rope_type"), "default"))
            || !"silu".equals(firstSet(values.get("hidden_act"), "silu"))
            || truthy(values.get("attention_bias")) || truthy(values.get("mlp_bias"));
        if (unsupported) {
            throw new IllegalArgumentException(path + ": this model uses settings that smalljson's Llama does not "
                                               + "support");
        }
        if (values.get("rope_theta") == null) {  // newer files keep it under rope_parameters; Llama's default is 10,000
            values.put("rope_theta", truthy(rope.get("rope_theta")) ? rope.get("rope_theta") : (Object) 10000.0);
        }
        if (values.get("head_dim") == null) {
            values.put("head_dim", whole(values.get("hidden_size")) / whole(values.get("num_attention_heads")));
        }
        if (values.get("num_key_value_heads") == null) {  // older Llama files: one key/value head per query head
            values.put("num_key_value_heads", values.get("num_attention_heads"));
        }
        ModelConfig config = new ModelConfig();
        config.vocabSize = whole(values.get("vocab_size"));
        config.hiddenSize = whole(values.get("hidden_size"));
        config.intermediateSize = whole(values.get("intermediate_size"));
        config.numHiddenLayers = whole(values.get("num_hidden_layers"));
        config.numAttentionHeads = whole(values.get("num_attention_heads"));
        config.numKeyValueHeads = whole(values.get("num_key_value_heads"));
        config.headDim = whole(values.get("head_dim"));
        config.rmsNormEps = (Number) values.get("rms_norm_eps");
        config.ropeTheta = (Number) values.get("rope_theta");
        config.maxPositionEmbeddings = whole(values.getOrDefault("max_position_embeddings", 8192L));
        config.tieWordEmbeddings = (Boolean) values.get("tie_word_embeddings");
        return config;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> orEmpty(Object value) {
        return value instanceof Map ? (Map<String, Object>) value : Map.of();
    }

    /** The first value that Python would see as true ({@code a or b or c}). */
    private static Object firstSet(Object... values) {
        for (Object value : values) {
            if (truthy(value)) {
                return value;
            }
        }
        return values[values.length - 1];
    }

    private static boolean truthy(Object value) {
        return value != null && !Boolean.FALSE.equals(value) && !"".equals(value)
            && !(value instanceof Number && ((Number) value).doubleValue() == 0);
    }

    private static int whole(Object value) {
        return ((Number) value).intValue();
    }

    /** Hugging Face's format, so a saved dense model also loads in the transformers library. */
    public void save(Path path) {
        Map<String, Object> data = new LinkedHashMap<>();
        data.put("architectures", List.of("LlamaForCausalLM"));
        data.put("model_type", "llama");
        data.put("hidden_act", "silu");
        data.put("vocab_size", vocabSize);
        data.put("hidden_size", hiddenSize);
        data.put("intermediate_size", intermediateSize);
        data.put("num_hidden_layers", numHiddenLayers);
        data.put("num_attention_heads", numAttentionHeads);
        data.put("num_key_value_heads", numKeyValueHeads);
        data.put("head_dim", headDim);
        data.put("rms_norm_eps", rmsNormEps);
        data.put("rope_theta", ropeTheta);
        data.put("max_position_embeddings", maxPositionEmbeddings);
        data.put("tie_word_embeddings", tieWordEmbeddings);
        try {
            Files.writeString(path, Json.indent(data, 1) + "\n", StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
