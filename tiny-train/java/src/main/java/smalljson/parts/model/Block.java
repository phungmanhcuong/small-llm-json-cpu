package smalljson.parts.model;

import smalljson.parts.layers.Module;

/**
 * The weights of one layer: attention and a feed-forward part, each with its norm. The model page (core.Model.block)
 * runs them: each part adds its result to the running numbers.
 */
public final class Block extends Module {
    private final RMSNorm inputLayernorm;
    private final Attention selfAttn;
    private final RMSNorm postAttentionLayernorm;
    private final FeedForward mlp;

    public Block(ModelConfig config) {
        inputLayernorm = part("input_layernorm", new RMSNorm(config.hiddenSize(), config.rmsNormEps().doubleValue()));
        selfAttn = part("self_attn", new Attention(config));
        postAttentionLayernorm = part("post_attention_layernorm",
                                      new RMSNorm(config.hiddenSize(), config.rmsNormEps().doubleValue()));
        mlp = part("mlp", new FeedForward(config.hiddenSize(), config.intermediateSize()));
    }

    public RMSNorm inputLayernorm() {
        return inputLayernorm;
    }

    public Attention selfAttn() {
        return selfAttn;
    }

    public RMSNorm postAttentionLayernorm() {
        return postAttentionLayernorm;
    }

    public FeedForward mlp() {
        return mlp;
    }
}
