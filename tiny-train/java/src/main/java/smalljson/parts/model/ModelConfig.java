package smalljson.parts.model;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The model's sizes, as a Hugging Face config.json gives them (Python: parts/model/config.py). A config never
 * changes once it is built, and it is checked when it is built. {@link #smolLM2} gives SmolLM2-135M's sizes and
 * {@link #builder} starts from them. Building from a config.json's settings is different: like Hugging Face,
 * {@link #fromMap} fills any setting the file leaves out with Llama's own default.
 */
public final class ModelConfig {
    private final int vocabSize;  // how many different tokens exist
    private final int hiddenSize;  // numbers per token between the layers
    private final int intermediateSize;  // width inside the feed-forward part
    private final int numHiddenLayers;  // how many layers
    private final int numAttentionHeads;  // query heads
    private final int numKeyValueHeads;  // key/value heads; each one is shared by 3 query heads
    private final int headDim;  // numbers per head
    private final Number rmsNormEps;  // kept as read (a whole number or a float), so that saving writes it as Python does
    private final Number ropeTheta;  // sets how fast the rotary angles turn
    private final int maxPositionEmbeddings;  // the longest text the model was made for
    private final boolean tieWordEmbeddings;  // the output layer reuses the input embeddings

    /** The settings of a builder, checked once: after this, a config never changes. */
    private ModelConfig(Builder builder) {
        vocabSize = builder.vocabSize;
        hiddenSize = builder.hiddenSize;
        intermediateSize = builder.intermediateSize;
        numHiddenLayers = builder.numHiddenLayers;
        numAttentionHeads = builder.numAttentionHeads;
        numKeyValueHeads = builder.numKeyValueHeads;
        headDim = builder.headDim;
        rmsNormEps = builder.rmsNormEps;
        ropeTheta = builder.ropeTheta;
        maxPositionEmbeddings = builder.maxPositionEmbeddings;
        tieWordEmbeddings = builder.tieWordEmbeddings;
        if (vocabSize <= 0 || hiddenSize <= 0 || intermediateSize <= 0 || numHiddenLayers <= 0 || numAttentionHeads <= 0
            || numKeyValueHeads <= 0 || headDim <= 0 || maxPositionEmbeddings <= 0) {
            throw new IllegalArgumentException("every size of a model must be above 0");
        }
        if (headDim % 2 != 0) {
            throw new IllegalArgumentException("head_dim must be even: rotary positions turn the numbers in pairs");
        }
        if (numAttentionHeads % numKeyValueHeads != 0) {
            throw new IllegalArgumentException("num_attention_heads must be a multiple of num_key_value_heads: each "
                                               + "key/value head serves the same number of query heads");
        }
        if (rmsNormEps == null || ropeTheta == null || !(rmsNormEps.doubleValue() > 0) || !(ropeTheta.doubleValue() > 0)
            || Double.isInfinite(rmsNormEps.doubleValue()) || Double.isInfinite(ropeTheta.doubleValue())) {
            throw new IllegalArgumentException("rms_norm_eps and rope_theta must be numbers above 0");
        }
    }

    /** SmolLM2-135M's sizes. */
    public static ModelConfig smolLM2() {
        return builder().build();
    }

    /**
     * Starts from SmolLM2-135M's sizes; change what differs, by name, then build:
     * {@code ModelConfig.builder().numHiddenLayers(2).build()} is SmolLM2 with 2 layers. Sizes that belong together
     * must be changed together: hiddenSize, numAttentionHeads, numKeyValueHeads and headDim.
     */
    public static Builder builder() {
        return new Builder();
    }

    /** Collects the settings of a config by name. {@link #build} checks them all at once. */
    public static final class Builder {
        private int vocabSize = 49152;
        private int hiddenSize = 576;
        private int intermediateSize = 1536;
        private int numHiddenLayers = 30;
        private int numAttentionHeads = 9;
        private int numKeyValueHeads = 3;
        private int headDim = 64;
        private Number rmsNormEps = 1e-5;
        private Number ropeTheta = 100000.0;
        private int maxPositionEmbeddings = 8192;
        private boolean tieWordEmbeddings = true;

        private Builder() {
        }

        public Builder vocabSize(int value) {
            vocabSize = value;
            return this;
        }

        public Builder hiddenSize(int value) {
            hiddenSize = value;
            return this;
        }

        public Builder intermediateSize(int value) {
            intermediateSize = value;
            return this;
        }

        public Builder numHiddenLayers(int value) {
            numHiddenLayers = value;
            return this;
        }

        public Builder numAttentionHeads(int value) {
            numAttentionHeads = value;
            return this;
        }

        public Builder numKeyValueHeads(int value) {
            numKeyValueHeads = value;
            return this;
        }

        public Builder headDim(int value) {
            headDim = value;
            return this;
        }

        public Builder rmsNormEps(Number value) {
            rmsNormEps = value;
            return this;
        }

        public Builder ropeTheta(Number value) {
            ropeTheta = value;
            return this;
        }

        public Builder maxPositionEmbeddings(int value) {
            maxPositionEmbeddings = value;
            return this;
        }

        public Builder tieWordEmbeddings(boolean value) {
            tieWordEmbeddings = value;
            return this;
        }

        /** The config, or an IllegalArgumentException that says which setting cannot be. */
        public ModelConfig build() {
            return new ModelConfig(this);
        }
    }

    public int vocabSize() {
        return vocabSize;
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    public int intermediateSize() {
        return intermediateSize;
    }

    public int numHiddenLayers() {
        return numHiddenLayers;
    }

    public int numAttentionHeads() {
        return numAttentionHeads;
    }

    public int numKeyValueHeads() {
        return numKeyValueHeads;
    }

    public int headDim() {
        return headDim;
    }

    public Number rmsNormEps() {
        return rmsNormEps;
    }

    public Number ropeTheta() {
        return ropeTheta;
    }

    public int maxPositionEmbeddings() {
        return maxPositionEmbeddings;
    }

    public boolean tieWordEmbeddings() {
        return tieWordEmbeddings;
    }

    /** What Hugging Face's LlamaConfig uses when a setting is missing from config.json. */
    private static final Map<String, Object> LLAMA_DEFAULTS = Map.of(
        "vocab_size", 32000L, "hidden_size", 4096L, "intermediate_size", 11008L, "num_hidden_layers", 32L,
        "num_attention_heads", 32L, "rms_norm_eps", 1e-6, "max_position_embeddings", 2048L,
        "tie_word_embeddings", false);

    /**
     * The settings of a config.json, already read (support.storage reads the file); source names the file in error
     * messages. Settings missing from it get the defaults of Hugging Face's Llama, not SmolLM2's.
     */
    public static ModelConfig fromMap(Map<String, Object> values, String source) {
        values = new LinkedHashMap<>(values);  // a copy, so the caller's map stays as it was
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
            throw new IllegalArgumentException(source + ": this model uses settings that smalljson's Llama does not "
                                               + "support");
        }
        if (values.get("rope_theta") == null) {  // newer files keep it under rope_parameters; Llama's default is 10,000
            values.put("rope_theta", truthy(rope.get("rope_theta")) ? rope.get("rope_theta") : (Object) 10000.0);
        }
        if (whole(values.get("num_attention_heads")) <= 0) {
            throw new IllegalArgumentException(source + ": num_attention_heads must be above 0");
        }
        if (values.get("head_dim") == null) {
            values.put("head_dim", whole(values.get("hidden_size")) / whole(values.get("num_attention_heads")));
        }
        if (values.get("num_key_value_heads") == null) {  // older Llama files: one key/value head per query head
            values.put("num_key_value_heads", values.get("num_attention_heads"));
        }
        return builder()
            .vocabSize(whole(values.get("vocab_size")))
            .hiddenSize(whole(values.get("hidden_size")))
            .intermediateSize(whole(values.get("intermediate_size")))
            .numHiddenLayers(whole(values.get("num_hidden_layers")))
            .numAttentionHeads(whole(values.get("num_attention_heads")))
            .numKeyValueHeads(whole(values.get("num_key_value_heads")))
            .headDim(whole(values.get("head_dim")))
            .rmsNormEps((Number) values.get("rms_norm_eps"))
            .ropeTheta((Number) values.get("rope_theta"))
            .maxPositionEmbeddings(whole(values.get("max_position_embeddings")))
            .tieWordEmbeddings((Boolean) values.get("tie_word_embeddings"))
            .build();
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

    /** The settings in Hugging Face's format, so a saved dense model also loads in the transformers library. */
    public Map<String, Object> toMap() {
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
        return data;
    }
}
