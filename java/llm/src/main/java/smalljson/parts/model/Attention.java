package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;

/**
 * Each token makes a query, a key and a value. A token's output is a mix of the values of the tokens before it
 * (and its own), weighted by how well its query matches their keys.
 */
public final class Attention extends Module {
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final Linear qProj;
    private final Linear kProj;
    private final Linear vProj;
    private final Linear oProj;

    public Attention(ModelConfig config) {
        heads = config.numAttentionHeads;
        kvHeads = config.numKeyValueHeads;
        headDim = config.headDim;
        qProj = part("q_proj", new Linear(config.hiddenSize, heads * headDim));
        kProj = part("k_proj", new Linear(config.hiddenSize, kvHeads * headDim));
        vProj = part("v_proj", new Linear(config.hiddenSize, kvHeads * headDim));
        oProj = part("o_proj", new Linear(heads * headDim, config.hiddenSize));
    }

    /**
     * x: (batch, length, 576). cache: this layer's entry of the key/value cache when writing an answer. mask:
     * true where a token may look; without one, each token sees itself and every token before it ("causal").
     */
    public Tensor forward(Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache.Entry cache) {
        int batch = x.dim(0);
        int length = x.dim(1);
        Tensor q = qProj.forward(x).reshape(batch, length, heads, headDim).transpose(1, 2);
        Tensor k = kProj.forward(x).reshape(batch, length, kvHeads, headDim).transpose(1, 2);
        Tensor v = vProj.forward(x).reshape(batch, length, kvHeads, headDim).transpose(1, 2);
        q = Functions.rotary(q, cos, sin);  // the same angles for every head
        k = Functions.rotary(k, cos, sin);
        if (cache != null) {  // the keys and values of the earlier tokens, then these
            Tensor[] all = cache.add(k, v);
            k = all[0];
            v = all[1];
        }
        Tensor out = Functions.attention(q, k, v, mask);  // (batch, heads, length, head_dim)
        return oProj.forward(out.transpose(1, 2).reshape(batch, length, heads * headDim));
    }
}
