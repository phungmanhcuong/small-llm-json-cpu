package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;

/**
 * One transformer layer and its parts, top-down, which every model kind uses (Python: architectures/common/blocks.py):
 *
 * <pre>
 *   Block            one layer: attention, then the feed-forward part, each added to the running numbers
 *   Attention        lets each token look at itself and the tokens before it
 *   FeedForward      works on each token alone (the "SwiGLU" design)
 *   RotaryEmbedding  tells attention where each token is (rotary positions)
 *   RMSNorm          keeps each token's numbers near 1 in size
 * </pre>
 *
 * The shape notes use SmolLM2-135M's sizes: 576 numbers per token, 9 query heads and 3 key/value heads of 64 numbers
 * each; {@code length} is the number of tokens in each row.
 */
public final class Blocks {
    private Blocks() {
    }
    /** One layer. Each part adds its result to the running numbers (a "residual" connection). */
    public static final class Block extends Module {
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

    /**
     * Each token makes a query, a key and a value. A token's output is a mix of the values of the tokens before it
     * (and its own), weighted by how well its query matches their keys.
     */
    public static final class Attention extends Module {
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

    /** A part that works on each token alone: the feed-forward part, or the mixture of experts that replaces it. */
    public abstract static class TokenPart extends Module {
        public abstract Tensor forward(Tensor x);
    }

    /**
     * Works on each token alone: widen (two ways), let one way gate the other, narrow again ("SwiGLU"):
     * down_proj(silu(gate_proj(x)) * up_proj(x)).
     */
    public static final class FeedForward extends TokenPart {
        private final Linear gateProj;
        private final Linear upProj;
        private final Linear downProj;

        public FeedForward(int hiddenSize, int innerSize) {
            this(new Linear(hiddenSize, innerSize), new Linear(hiddenSize, innerSize), new Linear(innerSize, hiddenSize));
        }

        private FeedForward(Linear gate, Linear up, Linear down) {
            gateProj = part("gate_proj", gate);
            upProj = part("up_proj", up);
            downProj = part("down_proj", down);
        }

        public Linear gateProj() {
            return gateProj;
        }

        /** A copy with weights of its own (Python: copy.deepcopy), for the experts of a mixture of experts. */
        public FeedForward copy() {
            FeedForward twin = new FeedForward(copyOf(gateProj), copyOf(upProj), copyOf(downProj));
            twin.train(training);
            return twin;
        }

        /** A Linear with a copy of this one's weight table (given as its table, so no random numbers are drawn). */
        private static Linear copyOf(Linear linear) {
            Parameter weight = linear.weight();
            Parameter copy = new Parameter(weight.data.clone(), weight.shape());
            copy.setRequiresGrad(weight.requiresGrad());
            return new Linear(weight.shape()[1], weight.shape()[0], copy);
        }

        @Override
        public Tensor forward(Tensor x) {
            return downProj.forward(Functions.silu(gateProj.forward(x)).mul(upProj.forward(x)));
        }
    }

    /**
     * Rotary positions (RoPE). Each query and key is cut into pairs of numbers, and each pair is turned by an angle
     * that grows with the token's position. Then the score between two tokens depends on how far apart they are.
     * Pair i turns at its own speed: theta^(-2i / head_dim) radians per position. Llama, and so SmolLM2, pairs number
     * i with number i + head_dim/2. It has no weights: the angles follow from the positions alone.
     */
    public static final class RotaryEmbedding extends Module {
        private final int headDim;
        private double theta;

        public RotaryEmbedding(int headDim, double theta) {
            this.headDim = headDim;
            this.theta = theta;
        }

        public double theta() {
            return theta;
        }

        /** Changes the turning speeds (a test uses it to show that the score check has teeth). */
        public void setTheta(double theta) {
            this.theta = theta;
        }

        /** The turning speed of each pair, in 32-bit numbers, worked out as the Python version does. */
        float[] speeds() {
            float[] speeds = new float[headDim / 2];
            float base = (float) theta;
            for (int i = 0; i < speeds.length; i++) {
                float exponent = (float) (2 * i) / headDim;
                speeds[i] = 1.0f / (float) Math.pow(base, exponent);
            }
            return speeds;
        }

        /** The cos and sin of every angle, (batch, length, head_dim) row after row, for positions (batch, length). */
        public float[][] forward(int[][] positions) {
            float[] speeds = speeds();
            int batch = positions.length;
            int length = positions[0].length;
            float[] cos = new float[batch * length * headDim];
            float[] sin = new float[cos.length];
            int half = headDim / 2;
            for (int b = 0; b < batch; b++) {
                for (int t = 0; t < length; t++) {
                    int at = (b * length + t) * headDim;
                    for (int i = 0; i < half; i++) {  // the two numbers of a pair sit half a head apart
                        float angle = (float) positions[b][t] * speeds[i];
                        cos[at + i] = (float) Math.cos(angle);
                        sin[at + i] = (float) Math.sin(angle);
                        cos[at + half + i] = cos[at + i];
                        sin[at + half + i] = sin[at + i];
                    }
                }
            }
            return new float[][] {cos, sin};
        }
    }

    /** Divides each token's numbers by their root mean square, then multiplies them by learned weights. */
    public static final class RMSNorm extends Module {
        private final Parameter weight;
        private final float eps;

        public RMSNorm(int size, double eps) {
            float[] ones = new float[size];
            java.util.Arrays.fill(ones, 1f);
            weight = weight("weight", new Parameter(ones, size));
            this.eps = (float) eps;
        }

        public Tensor forward(Tensor x) {
            return Functions.rmsNorm(x, weight, eps);
        }
    }
}
