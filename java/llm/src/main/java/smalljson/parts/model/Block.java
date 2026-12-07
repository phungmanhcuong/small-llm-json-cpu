package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Module;

/** One layer. Each part adds its result to the running numbers (a "residual" connection). */
public final class Block extends Module {
    private final RMSNorm inputLayernorm;
    private final Attention selfAttn;
    private final RMSNorm postAttentionLayernorm;
    private TokenPart mlp;

    public Block(ModelConfig config) {
        inputLayernorm = part("input_layernorm", new RMSNorm(config.hiddenSize, config.rmsNormEps.doubleValue()));
        selfAttn = part("self_attn", new Attention(config));
        postAttentionLayernorm = part("post_attention_layernorm",
                                      new RMSNorm(config.hiddenSize, config.rmsNormEps.doubleValue()));
        mlp = part("mlp", new FeedForward(config.hiddenSize, config.intermediateSize));
    }

    public TokenPart mlp() {
        return mlp;
    }

    /** Replaces the feed-forward part (the MoE kind puts its experts here); the name "mlp" keeps its place. */
    public void setMlp(TokenPart replacement) {
        mlp = part("mlp", replacement);
    }

    public Tensor forward(Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache.Entry cache) {
        Tensor y = x.add(selfAttn.forward(inputLayernorm.forward(x), cos, sin, mask, cache));
        return y.add(mlp.forward(postAttentionLayernorm.forward(y)));
    }
}
