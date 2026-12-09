package smalljson.parts.kinds.dynconv;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Parameter;

/**
 * A linear layer, then a dynamic convolution of its output. The layer's own weight keeps its name ("weight"), so the
 * trained SmolLM2 weights load as before; the convolution adds three tables:
 *
 * <pre>
 * conv_in     (rank, inputs)          the layer's input -> rank numbers per token (spread 0.02 at first)
 * conv_mix    (rank, taps * outputs)  rank numbers -> the token's own mixing weights (0 at first)
 * conv_still  (taps, outputs)         mixing weights that every token uses (0 at first)
 * </pre>
 *
 * When writing, the model reads the prompt, then one new token at a time; the layer keeps the outputs of the last
 * taps - 1 tokens so the new tokens can mix them in (the same answer as running the whole text). A run that goes on
 * from earlier tokens (its first token is past position 0) uses them; any other run starts afresh.
 */
public final class ConvLinear extends Linear {
    private final Parameter convIn;
    private final Parameter convMix;
    private final Parameter convStill;
    private final int taps;
    private final TokenPlaces places;
    private float[] kept;  // outputs of the last taps - 1 tokens, row after row, for writing one token at a time
    private int keptTokens;

    ConvLinear(Linear linear, TokenPlaces places, int rank, int taps) {
        super(linear.weight().dim(1), linear.weight().dim(0), linear.weight());
        int outputs = linear.weight().dim(0);
        int inputs = linear.weight().dim(1);
        convIn = weight("conv_in", new Parameter(Init.normal(rank * inputs, 0.0, 0.02), rank, inputs));
        convMix = weight("conv_mix", new Parameter(new float[rank * taps * outputs], rank, taps * outputs));
        convStill = weight("conv_still", new Parameter(new float[taps * outputs], taps, outputs));
        this.taps = taps;
        this.places = places;
        train(linear.isTraining());
    }

    public Parameter convMix() {
        return convMix;
    }

    public Parameter convStill() {
        return convStill;
    }

    @Override
    public Tensor forward(Tensor x) {
        Tensor out = Functions.linear(x, weight());
        Tensor summary = Functions.linear(x, convIn);
        int rows = out.dim(0);
        int length = out.dim(1);
        int width = out.dim(2);
        int[] reach = places.now(rows, length);
        float[] earlier = null;
        int held = 0;
        if (kept != null && kept.length == rows * keptTokens * width && firstColumnMin(reach, rows, length) > 0) {
            // Writing goes on from the tokens before (no row starts at position 0): mix in the kept ones. A run that
            // starts a text (training, or the whole prompt) starts at position 0 and keeps nothing from before.
            earlier = kept;
            held = keptTokens;
        }
        Tensor y = Functions.dynConv(out, summary, convMix, convStill, reach, earlier, held);
        keep(out.data(), earlier, held, rows, length, width);
        return y;
    }

    /** Keeps the outputs of the last taps - 1 tokens (the kept ones, then this run's). */
    private void keep(float[] now, float[] earlier, int held, int rows, int length, int width) {
        int total = held + length;
        int count = Math.min(taps - 1, total);
        float[] next = new float[rows * count * width];
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < count; i++) {
                int place = total - count + i;  // place among the kept tokens and this run's
                int to = (r * count + i) * width;
                if (place < held) {
                    System.arraycopy(earlier, (r * held + place) * width, next, to, width);
                } else {
                    System.arraycopy(now, (r * length + place - held) * width, next, to, width);
                }
            }
        }
        kept = next;
        keptTokens = count;
    }

    /** The smallest position among the first tokens of the rows. */
    private static int firstColumnMin(int[] reach, int rows, int length) {
        int least = Integer.MAX_VALUE;
        for (int r = 0; r < rows; r++) {
            least = Math.min(least, reach[r * length]);
        }
        return least;
    }
}
