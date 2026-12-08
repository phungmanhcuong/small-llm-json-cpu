package smalljson.parts.model;

import smalljson.parts.layers.Module;
import smalljson.parts.values.Angles;
import smalljson.parts.values.Positions;

/**
 * Rotary positions (RoPE). Each query and key is cut into pairs of numbers, and each pair is turned by an angle
 * that grows with the token's position. Then the score between two tokens depends on how far apart they are.
 * Pair i turns at its own speed: theta^(-2i / head_dim) radians per position. Llama, and so SmolLM2, pairs number
 * i with number i + head_dim/2. It has no weights: the angles follow from the positions alone.
 */
public final class RotaryEmbedding extends Module {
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
    public Angles forward(Positions positions) {
        float[] speeds = speeds();
        int batch = positions.rows();
        int length = positions.width();
        float[] cos = new float[batch * length * headDim];
        float[] sin = new float[cos.length];
        int half = headDim / 2;
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < length; t++) {
                int at = (b * length + t) * headDim;
                for (int i = 0; i < half; i++) {  // the two numbers of a pair sit half a head apart
                    float angle = (float) positions.at(b, t) * speeds[i];
                    cos[at + i] = (float) Math.cos(angle);
                    sin[at + i] = (float) Math.sin(angle);
                    cos[at + half + i] = cos[at + i];
                    sin[at + half + i] = sin[at + i];
                }
            }
        }
        return new Angles(cos, sin, batch, length, headDim);
    }
}
